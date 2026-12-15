// mode "mixed" (extra to part 4): one submit per "token" = a streaming kernel (<mib> MiB read + <mib> MiB written) followed by a chain of
// N barrier-separated tiny dispatches; the GPU timestamps bracket only the chain. Shows whether the memory clock stays up when heavy and tiny phases alternate.
static void mode_mixed(int argc, char **argv) {
    uint32_t mib = argc > 0 ? atoi(argv[0]) : 1024, N = 500; double dur = 8, pre = 3;
    for (int i = 1; i + 1 < argc; i += 2) { if (!strcmp(argv[i], "--n")) N = atoi(argv[i + 1]); else if (!strcmp(argv[i], "--dur")) dur = atof(argv[i + 1]); else if (!strcmp(argv[i], "--pre")) pre = atof(argv[i + 1]); }
    chain_init();
    Sampler sp; char path[600]; snprintf(path, sizeof path, "%s.samples.csv", g_prefix); sampler_start(&sp, path, 20);
    Buf s = mkbuf(1ull << 30, 0), d = mkbuf(1ull << 30, 0); VkPipeline ps = mkpipe("stream", 0, NULL);
    BR r[4] = { { s.b, 0, VK_WHOLE_SIZE }, { d.b, 0, VK_WHOLE_SIZE }, { s.b, 0, VK_WHOLE_SIZE }, { d.b, 0, VK_WHOLE_SIZE } }; VkDescriptorSet sset = mkset(r);
    VkCommandBuffer cb = newcb(); cb_begin(cb); vkCmdResetQueryPool(cb, qp, 0, 2);
    vkCmdFillBuffer(cb, bA.b, 0, 16, 0); vkCmdFillBuffer(cb, bB.b, 0, 16, 0); bar_x2c(cb);
    if (mib) {
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, ps); vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &sset, 0, NULL);
        vkCmdDispatch(cb, mib * 16, 1, 1); bar_cc(cb);
    }
    ts_write(cb, 0);
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pInc[0]); vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &setSame, 0, NULL);
    for (uint32_t i = 0; i < N; i++) { vkCmdDispatch(cb, 1, 1, 1); if (i + 1 < N) bar_cc(cb); }
    ts_write(cb, 1); bar_c2x(cb); VkBufferCopy bc = { 0, 0, 4 }; vkCmdCopyBuffer(cb, bA.b, bRB.b, 1, &bc); CK(vkEndCommandBuffer(cb));
    usleep((useconds_t)(pre * 1e6));
    size_t cap = 200000, n = 0; LoopRec *lr = malloc(sizeof(LoopRec) * cap); double tl0 = now_us();
    printf("{\"mode\":\"mixed\",\"event\":\"loop_start\",\"t_ms\":%.1f,\"stream_mib\":%u,\"N\":%u}\n", (tl0 - g_t0_us) / 1000, mib, N);
    uint32_t bad = 0;
    while (now_us() - tl0 < dur * 1e6 && n < cap) {
        double t0 = now_us(); submit_cb(cb, fence); wait_fence(); double t2 = now_us();
        lr[n].t_ms = (t0 - g_t0_us) / 1000.0; lr[n].tot = t2 - t0; lr[n].gpu = gpu_us(); n++; if (*(volatile uint32_t *)bRB.map != N) bad++;
    }
    usleep(300000); sampler_stop(&sp);
    snprintf(path, sizeof path, "%s.loop.csv", g_prefix); FILE *f = fopen(path, "w"); fprintf(f, "t_ms,host_total_us,gpu_us\n");
    for (size_t i = 0; i < n; i++) fprintf(f, "%.2f,%.1f,%.1f\n", lr[i].t_ms, lr[i].tot, lr[i].gpu); fclose(f);
    double *g = malloc(8 * n), *h = malloc(8 * n); for (size_t i = 0; i < n; i++) { g[i] = lr[i].gpu; h[i] = lr[i].tot; }
    size_t k = n < 20 ? n : 20;
    printf("{\"mode\":\"mixed\",\"event\":\"summary\",\"stream_mib\":%u,\"N\":%u,\"iterations\":%zu,\"bad_values\":%u,", mib, N, n, bad);
    jst("chain_gpu_us", stats(g, n)); jst("token_host_total_us", stats(h, n)); jst("chain_gpu_us_last20", stats(g + n - k, k)); printf("\"end\":1}\n");
}

// mode "multicb": the same N-dispatch barrier chain recorded as C command buffers submitted together in ONE vkQueueSubmit2.
// Also accepts "--ns a,b,c" via argv to probe the host-overhead knee seen between N=1000 and N=3000.
static void mode_multicb(int argc, char **argv) {
    chain_init();
    uint32_t Ns[8] = { 3000, 6000 }; int nn = 2; uint32_t Cs[] = { 1, 3, 10, 30 };
    if (argc > 0) { nn = 0; char *t = strtok(argv[0], ","); while (t && nn < 8) { Ns[nn++] = atoi(t); t = strtok(NULL, ","); } }
    for (int a = 0; a < nn; a++) for (int c = 0; c < 4; c++) {
        uint32_t N = Ns[a], C = Cs[c]; if (N % C) continue; uint32_t per = N / C;
        VkCommandBuffer cbs[64]; VkCommandBufferSubmitInfo ci[64];
        for (uint32_t i = 0; i < C; i++) { cbs[i] = (C == 1) ? rec_split(1, 1, N) : rec_split(i == 0, i == C - 1, per); ci[i] = (VkCommandBufferSubmitInfo){ .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO, .commandBuffer = cbs[i] }; }
        VkSubmitInfo2 si = { .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2, .commandBufferInfoCount = C, .pCommandBufferInfos = ci };
        Rep *r = malloc(sizeof(Rep) * g_reps);
        for (int it = -g_warm; it < g_reps; it++) {
            double t0 = now_us(); CK(vkQueueSubmit2(q, 1, &si, fence)); double t1 = now_us(); wait_fence(); double t2 = now_us();
            if (it >= 0) { r[it].sub = t1 - t0; r[it].tot = t2 - t0; r[it].gpu = gpu_us(); r[it].val = *(volatile uint32_t *)bRB.map; }
        }
        char nm[64]; snprintf(nm, sizeof nm, "onesubmit_%ucmdbufs", C); emit_reps("multicb", nm, N, C, 0, r, g_reps, N, 1); free(r);
        fprintf(stderr, "multicb N=%u C=%u done\n", N, C);
        for (uint32_t i = 0; i < C; i++) vkFreeCommandBuffers(dev, cpool, 1, &cbs[i]);
    }
}

// mode "flagwait": where does the host-visible tail on long submits come from? The chain's last transfer writes the final value into
// host-visible memory; the host spins on that memory (completion as seen through memory) and, separately, waits on the fence.
static void mode_flagwait(void) {
    chain_init(); uint32_t Ns[] = { 1000, 1500, 2000, 3000 }; g_marker = 1;
    for (int a = 0; a < 4; a++) {
        uint32_t N = Ns[a]; VkCommandBuffer cb = record_chain(V_BAR, N); int reps = g_reps;
        double *tf = malloc(8 * reps), *tfe = malloc(8 * reps), *tg = malloc(8 * reps), *ts_ = malloc(8 * reps), *te_ = malloc(8 * reps);
        for (int it = -g_warm; it < reps; it++) {
            *(volatile uint32_t *)bRB.map = 0xFFFFFFFFu; ((volatile uint32_t *)bRB.map)[16] = 0; ((volatile uint32_t *)bRB.map)[17] = 0;
            double t0 = now_us(); submit_cb(cb, fence); double tst = 0, ten = 0;
            while (*(volatile uint32_t *)bRB.map != N) { if (!tst && ((volatile uint32_t *)bRB.map)[16] == 1) tst = now_us(); if (!ten && ((volatile uint32_t *)bRB.map)[17] == 1) ten = now_us(); if (now_us() - t0 > 5e6) break; }
            double t1 = now_us(); wait_fence(); double t2 = now_us();
            if (it >= 0) { tf[it] = t1 - t0; tfe[it] = t2 - t0; tg[it] = gpu_us(); ts_[it] = tst ? tst - t0 : -1; te_[it] = ten ? ten - t0 : -1; }
        }
        printf("{\"mode\":\"flagwait\",\"N\":%u,", N); jst("gpu_window_us", stats(tg, reps)); jst("host_sees_value_us", stats(tf, reps)); jst("fence_done_us", stats(tfe, reps)); jst("host_sees_start_marker_us", stats(ts_, reps)); jst("host_sees_end_marker_after_ts1_us", stats(te_, reps)); printf("\"end\":1}\n");
        fprintf(stderr, "flagwait N=%u gpu=%.1f start_seen=%.1f end_marker_seen=%.1f value_seen=%.1f fence=%.1f\n", N, stats(tg, reps).med, stats(ts_, reps).med, stats(te_, reps).med, stats(tf, reps).med, stats(tfe, reps).med);
        vkFreeCommandBuffers(dev, cpool, 1, &cb); free(tf); free(tfe); free(tg); free(ts_); free(te_);
    }
}
