// VK_EXT_device_generated_commands probe (optional part 5a): N sequences of {execution-set pipeline index, 16 B push data, dispatch(1,1,1)}
// recorded as ONE vkCmdExecuteGeneratedCommandsEXT. There is no barrier token, so sequences are not ordered against each other
// by the API; the comparison baseline is the same work as plain vkCmdBindPipeline+vkCmdPushConstants+vkCmdDispatch with no barriers.
static void mode_dgc(void) {
    chain_init();
    VkPhysicalDeviceDeviceGeneratedCommandsPropertiesEXT dp = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEVICE_GENERATED_COMMANDS_PROPERTIES_EXT };
    VkPhysicalDeviceProperties2 p2 = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, .pNext = &dp };
    vkGetPhysicalDeviceProperties2(pd, &p2);
    printf("{\"mode\":\"dgc_props\",\"maxIndirectPipelineCount\":%u,\"maxIndirectSequenceCount\":%u,\"maxIndirectCommandsTokenCount\":%u,\"maxIndirectCommandsTokenOffset\":%u,\"maxIndirectCommandsIndirectStride\":%u,\"shaderStagesPipelineBinding\":%u}\n",
           dp.maxIndirectPipelineCount, dp.maxIndirectSequenceCount, dp.maxIndirectCommandsTokenCount, dp.maxIndirectCommandsTokenOffset, dp.maxIndirectCommandsIndirectStride, dp.supportedIndirectCommandsShaderStagesPipelineBinding);
    PFN_vkCreateIndirectCommandsLayoutEXT cLay = (void *)vkGetDeviceProcAddr(dev, "vkCreateIndirectCommandsLayoutEXT");
    PFN_vkCreateIndirectExecutionSetEXT cEs = (void *)vkGetDeviceProcAddr(dev, "vkCreateIndirectExecutionSetEXT");
    PFN_vkUpdateIndirectExecutionSetPipelineEXT uEs = (void *)vkGetDeviceProcAddr(dev, "vkUpdateIndirectExecutionSetPipelineEXT");
    PFN_vkGetGeneratedCommandsMemoryRequirementsEXT gMem = (void *)vkGetDeviceProcAddr(dev, "vkGetGeneratedCommandsMemoryRequirementsEXT");
    PFN_vkCmdExecuteGeneratedCommandsEXT exec = (void *)vkGetDeviceProcAddr(dev, "vkCmdExecuteGeneratedCommandsEXT");
    if (!cLay || !cEs || !uEs || !gMem || !exec) { fprintf(stderr, "dgc entry points missing\n"); return; }

    // indirect-bindable copies of the 26 pc pipelines
    VkPipelineCreateFlags2CreateInfo f2 = { .sType = VK_STRUCTURE_TYPE_PIPELINE_CREATE_FLAGS_2_CREATE_INFO, .flags = VK_PIPELINE_CREATE_2_INDIRECT_BINDABLE_BIT_EXT };
    VkPipeline dpipe[26]; g_pipe_pnext = &f2;
    for (uint32_t p = 0; p < 26; p++) dpipe[p] = mkpipe("inc_pc", 1, &p);
    g_pipe_pnext = NULL;
    VkIndirectExecutionSetPipelineInfoEXT epi = { .sType = VK_STRUCTURE_TYPE_INDIRECT_EXECUTION_SET_PIPELINE_INFO_EXT, .initialPipeline = dpipe[0], .maxPipelineCount = 26 };
    VkIndirectExecutionSetCreateInfoEXT eci = { .sType = VK_STRUCTURE_TYPE_INDIRECT_EXECUTION_SET_CREATE_INFO_EXT, .type = VK_INDIRECT_EXECUTION_SET_INFO_TYPE_PIPELINES_EXT, .info.pPipelineInfo = &epi };
    VkIndirectExecutionSetEXT es; CK(cEs(dev, &eci, NULL, &es));
    VkWriteIndirectExecutionSetPipelineEXT wr[26]; for (uint32_t p = 0; p < 26; p++) wr[p] = (VkWriteIndirectExecutionSetPipelineEXT){ VK_STRUCTURE_TYPE_WRITE_INDIRECT_EXECUTION_SET_PIPELINE_EXT, NULL, p, dpipe[p] };
    uEs(dev, es, 26, wr);

    VkIndirectCommandsExecutionSetTokenEXT est = { VK_INDIRECT_EXECUTION_SET_INFO_TYPE_PIPELINES_EXT, VK_SHADER_STAGE_COMPUTE_BIT };
    VkIndirectCommandsPushConstantTokenEXT pct = { { VK_SHADER_STAGE_COMPUTE_BIT, 0, 16 } };
    VkIndirectCommandsLayoutTokenEXT tok[3] = {
        { VK_STRUCTURE_TYPE_INDIRECT_COMMANDS_LAYOUT_TOKEN_EXT, NULL, VK_INDIRECT_COMMANDS_TOKEN_TYPE_EXECUTION_SET_EXT, { .pExecutionSet = &est }, 0 },
        { VK_STRUCTURE_TYPE_INDIRECT_COMMANDS_LAYOUT_TOKEN_EXT, NULL, VK_INDIRECT_COMMANDS_TOKEN_TYPE_PUSH_CONSTANT_EXT, { .pPushConstant = &pct }, 4 },
        { VK_STRUCTURE_TYPE_INDIRECT_COMMANDS_LAYOUT_TOKEN_EXT, NULL, VK_INDIRECT_COMMANDS_TOKEN_TYPE_DISPATCH_EXT, { 0 }, 20 } };
    VkIndirectCommandsLayoutCreateInfoEXT lci = { .sType = VK_STRUCTURE_TYPE_INDIRECT_COMMANDS_LAYOUT_CREATE_INFO_EXT, .shaderStages = VK_SHADER_STAGE_COMPUTE_BIT,
        .indirectStride = 32, .pipelineLayout = pl, .tokenCount = 3, .pTokens = tok };
    VkIndirectCommandsLayoutEXT lay; CK(cLay(dev, &lci, NULL, &lay));

    uint32_t Ns[] = { 100, 1000, 3000 };
    for (int k = 0; k < 3; k++) {
        uint32_t N = Ns[k];
        Buf st = mkbuf(N * 32, 1), ind = mkbuf(N * 32, 0); uint32_t *w = st.map; uint64_t expect = 0;
        for (uint32_t i = 0; i < N; i++) { uint32_t *s = w + 8 * i; memset(s, 0, 32); s[0] = i % 26; s[1] = 1 + i % 3; s[5] = s[6] = s[7] = 1; expect += 1 + i % 3 + i % 26; }
        { VkCommandBuffer cb = newcb(); cb_begin(cb); VkBufferCopy c = { 0, 0, N * 32 }; vkCmdCopyBuffer(cb, st.b, ind.b, 1, &c); CK(vkEndCommandBuffer(cb)); submit_cb(cb, fence); wait_fence(); vkFreeCommandBuffers(dev, cpool, 1, &cb); }
        freebuf(&st);
        VkGeneratedCommandsMemoryRequirementsInfoEXT mri = { .sType = VK_STRUCTURE_TYPE_GENERATED_COMMANDS_MEMORY_REQUIREMENTS_INFO_EXT, .indirectExecutionSet = es, .indirectCommandsLayout = lay, .maxSequenceCount = N };
        VkMemoryRequirements2 mr2 = { .sType = VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2 }; gMem(dev, &mri, &mr2);
        // preprocess buffer
        VkBufferUsageFlags2CreateInfo u2 = { .sType = VK_STRUCTURE_TYPE_BUFFER_USAGE_FLAGS_2_CREATE_INFO, .usage = VK_BUFFER_USAGE_2_PREPROCESS_BUFFER_BIT_EXT | VK_BUFFER_USAGE_2_SHADER_DEVICE_ADDRESS_BIT };
        VkBufferCreateInfo bi = { .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .pNext = &u2, .size = mr2.memoryRequirements.size, .sharingMode = VK_SHARING_MODE_EXCLUSIVE };
        VkBuffer pb; CK(vkCreateBuffer(dev, &bi, NULL, &pb)); VkMemoryRequirements mr; vkGetBufferMemoryRequirements(dev, pb, &mr);
        uint32_t mt = find_mem(mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT); if (mt == UINT32_MAX) mt = find_mem(mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0);
        VkMemoryAllocateFlagsInfo fi = { .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO, .flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT };
        VkMemoryAllocateInfo ai = { .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .pNext = &fi, .allocationSize = mr.size, .memoryTypeIndex = mt }; VkDeviceMemory pm;
        CK(vkAllocateMemory(dev, &ai, NULL, &pm)); CK(vkBindBufferMemory(dev, pb, pm, 0));
        VkBufferDeviceAddressInfo da = { .sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO, .buffer = pb }; VkDeviceAddress paddr = vkGetBufferDeviceAddress(dev, &da);

        VkCommandBuffer cb = newcb(); cb_begin(cb); vkCmdResetQueryPool(cb, qp, 0, 2);
        vkCmdFillBuffer(cb, bA.b, 0, 16, 0); vkCmdFillBuffer(cb, bB.b, 0, 16, 0); bar_x2c(cb); ts_write(cb, 0);
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, dpipe[0]);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &setSame, 0, NULL);
        VkGeneratedCommandsInfoEXT gi = { .sType = VK_STRUCTURE_TYPE_GENERATED_COMMANDS_INFO_EXT, .shaderStages = VK_SHADER_STAGE_COMPUTE_BIT, .indirectExecutionSet = es, .indirectCommandsLayout = lay,
            .indirectAddress = ind.addr, .indirectAddressSize = (VkDeviceSize)N * 32, .preprocessAddress = paddr, .preprocessSize = mr2.memoryRequirements.size, .maxSequenceCount = N };
        exec(cb, VK_FALSE, &gi);
        ts_write(cb, 1); bar_c2x(cb); VkBufferCopy bc = { 0, 0, 4 }; vkCmdCopyBuffer(cb, bA.b, bRB.b, 1, &bc); CK(vkEndCommandBuffer(cb));
        Rep *r = malloc(sizeof(Rep) * g_reps);
        for (int i = -g_warm; i < g_reps; i++) { Rep x = run_cb(cb); if (i >= 0) r[i] = x; }
        char nm[64]; snprintf(nm, sizeof nm, "dgc_seq_pipe26_pc16_N%u", N);
        snprintf(g_extra, sizeof g_extra, "\"preprocess_bytes\":%llu,", (unsigned long long)mr2.memoryRequirements.size);
        emit_reps("dgc", nm, N, 1, 0, r, g_reps, expect, 1); free(r);
        vkFreeCommandBuffers(dev, cpool, 1, &cb); vkDeviceWaitIdle(dev); vkDestroyBuffer(dev, pb, NULL); vkFreeMemory(dev, pm, NULL); freebuf(&ind);
    }
    // baseline: identical work through plain commands, no barriers
    for (int k = 0; k < 3; k++) measure_chain(V_PCPIPE_NB, Ns[k], "dgc_baseline");
}
