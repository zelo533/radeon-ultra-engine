# rue_engine: model manifest + loader, per-sequence state, step buffer, host side of a token step (n-gram hash, gathers),
# StepPlan + validator + workspace + executor. Depends on rue_common, rue_gguf, rue_quant, rue_vk, rue_kernels.
find_package(Threads REQUIRED)

# The tests of this directory are registered by add_test() below; the 8-bit cache's copies of them (end of this file) need each test's command line, which get_test_property() cannot give
# back, so add_test() is wrapped here: the original call is made with every argument as a bracket argument (a ';' inside an argument, as in `--cases "a,b;c,d"`, stays inside it: forwarding
# ${ARGV} would split it) and the arguments after COMMAND are kept, as the text of bracket arguments, in a global property.
function(add_test)
  set(_call "")
  math(EXPR _lastarg "${ARGC} - 1")
  foreach(_i RANGE 0 ${_lastarg})
    string(APPEND _call " [==[${ARGV${_i}}]==]")
  endforeach()
  cmake_language(EVAL CODE "_add_test(${_call})")
  if(ARGV0 STREQUAL "NAME")
    set(_text "")
    set(_seen FALSE)
    math(EXPR _last "${ARGC} - 1")
    foreach(_i RANGE 2 ${_last})
      if(_seen)
        string(APPEND _text " [==[${ARGV${_i}}]==]")
      elseif(ARGV${_i} STREQUAL "COMMAND")
        set(_seen TRUE)
      endif()
    endforeach()
    set_property(GLOBAL PROPERTY RUE_CMD_${ARGV1} "${_text}")
  endif()
endfunction()

include(RueShaders)
add_library(rue_engine STATIC manifest.cpp loader.cpp state.cpp kv_cache.cpp host_step.cpp plan.cpp sysinfo.cpp decode_plan.cpp gpu_core.cpp dflash2_gpu.cpp dflash2_plan.cpp prefill_plan.cpp gpu_prefill.cpp window_verify.cpp prefill_taps.cpp anatomy.cpp)
# (verify_seq.cpp and mtp_drafter.cpp are appended to rue_engine below, the round loop and the copy drafter to rue_serve)
# the engine's own small shaders (decode_*.comp); they use the act32 include of src/kernels
rue_add_shaders(rue_engine SYMBOL rue::engine::decode_shaders GLOB "glsl/*.comp"
                INCLUDE_DIRS "${CMAKE_SOURCE_DIR}/src/kernels/glsl/include" "${CMAKE_SOURCE_DIR}/src/vk/glsl/include")
target_include_directories(rue_engine PUBLIC "${CMAKE_SOURCE_DIR}/src")
target_link_libraries(rue_engine PUBLIC rue_kernels rue_vk rue_quant rue_gguf rue_common Threads::Threads)

# Experiment S0 (docs/DESIGN-review.md F2): which submit shape does one token step take? Own device with both queue families.
add_executable(rue-s0 s0_submit_shape.cpp)
target_link_libraries(rue-s0 PRIVATE rue_kernels)

# Plumbing proof: a synthetic 40-layer plan of real hyper-connection matrices replayed 1,000 times through the host loop.
add_executable(rue-plumb plumb_main.cpp)
target_link_libraries(rue-plumb PRIVATE rue_engine)

# Host-side experiments of the GPU decode loop: look-ahead mailbox round trip, step anatomy.
add_executable(rue-thost thost_probe.cpp)
target_link_libraries(rue-thost PRIVATE rue_engine)

# The fingerprint of a model file's output matrix and the source of head_kappa.hpp (tools/headstudy/README.md).
add_executable(rue-headtable head_table_main.cpp)
target_link_libraries(rue-headtable PRIVATE rue_engine)

add_executable(rue_engine_test engine_unit_test.cpp)
target_link_libraries(rue_engine_test PRIVATE rue_engine)
add_test(NAME engine_unit COMMAND rue_engine_test)
set_tests_properties(engine_unit PROPERTIES LABELS unit)

add_executable(rue_engine_model_test engine_model_test.cpp)
target_link_libraries(rue_engine_model_test PRIVATE rue_engine)
add_test(NAME engine_model COMMAND rue_engine_model_test)
set_tests_properties(engine_model PROPERTIES LABELS model SKIP_RETURN_CODE 77 TIMEOUT 1200)

add_executable(rue_engine_gpu_test engine_gpu_test.cpp)
target_link_libraries(rue_engine_gpu_test PRIVATE rue_engine)
add_test(NAME engine_gpu COMMAND rue_engine_gpu_test)
set_tests_properties(engine_gpu PROPERTIES LABELS gpu SKIP_RETURN_CODE 77 TIMEOUT 1200)

# The serving path: engines behind the token-level interface (api.hpp) and the chat backend for the HTTP server.
#   api.cpp                make_ref_engine / make_gpu_engine: by the file's architecture to the qwen4 engines below or to rue_nc
#   ref_engine.cpp         make_qwen4_ref_engine: Engine/Session on the CPU reference (src/ref)
#   gpu_engine.cpp         make_qwen4_gpu_engine: Engine / Session on GpuCore (gpu_core.cpp, decode_plan.cpp in rue_engine)
#   serve_sampler.cpp      the CPU sampler (exact rule in serve_sampler.hpp)
#   chat_backend.cpp       server::Backend: chat prompt -> session -> events (rue_server is only needed by users of it)
if(TARGET rue_ref AND TARGET rue_tok)
  add_library(rue_serve STATIC api.cpp ref_engine.cpp gpu_engine.cpp serve_sampler.cpp chat_backend.cpp)
  target_include_directories(rue_serve PUBLIC "${CMAKE_SOURCE_DIR}/src")
  target_link_libraries(rue_serve PUBLIC rue_engine rue_ref rue_tok rue_gguf rue_json rue_common)
  # api.cpp: the public factories; they send a nemochonk file to rue_nc (configured later, hence the variable of the top level)
  if(RUE_HAVE_NC)
    target_link_libraries(rue_serve PUBLIC rue_nc)
  else()
    target_compile_definitions(rue_serve PRIVATE RUE_WITHOUT_NC)
  endif()
  if(TARGET rue_draft)   # the round loop, the copy drafter and the policy
    target_sources(rue_serve PRIVATE round_loop.cpp copy_drafter.cpp)
    target_link_libraries(rue_serve PUBLIC rue_draft)
  endif()
endif()

if(TARGET rue_serve)
  add_executable(rue_serve_sampler_test serve_sampler_test.cpp)
  target_link_libraries(rue_serve_sampler_test PRIVATE rue_serve)
  add_test(NAME serve_sampler COMMAND rue_serve_sampler_test)
  set_tests_properties(serve_sampler PROPERTIES LABELS unit)

  # the factories' dispatch on the model file's architecture (synthetic metadata-only GGUF files; no model, no card)
  add_executable(rue_api_dispatch_test api_dispatch_test.cpp)
  target_link_libraries(rue_api_dispatch_test PRIVATE rue_serve)
  add_test(NAME api_dispatch COMMAND rue_api_dispatch_test)
  set_tests_properties(api_dispatch PROPERTIES LABELS unit)
endif()

# GPU parity and bring-up tool: per block kind errors against the CPU reference in feed mode, chained runs, logits (label gpu + model).
if(TARGET rue_ref AND TARGET rue_tok)
  add_executable(rue-gpuparity gpu_parity.cpp)
  target_link_libraries(rue-gpuparity PRIVATE rue_engine rue_ref rue_tok)
  # the GPU decode assembly: per block kind (feed), error growth and logits (chained), against the llama.cpp oracle, past 2,051 cells (indexer plan)
  # independent verification tool: stability, determinism, Session edge cases
  # batched prompt reading against plain decode steps, feeds cut at other positions, the oracle
  add_executable(rue-prefillparity gpu_prefill_parity.cpp)
  target_link_libraries(rue-prefillparity PRIVATE rue_serve rue_engine rue_tok)
  # the multiple-choice test with a long reference text in front of every question (the text is read once, the state restored per question); docs: research/q4ctx/RESULT.md
  add_executable(rue-iq iq_ctx_main.cpp)
  target_link_libraries(rue-iq PRIVATE rue_serve rue_engine rue_tok)
  add_executable(rue-gpuqa gpu_qa.cpp)
  target_link_libraries(rue-gpuqa PRIVATE rue_serve rue_engine rue_ref rue_tok)
  add_test(NAME gpu_qa_ctx COMMAND rue-gpuqa --mode ctxcheck)                    # the 131,072-cell limit is refused before the card is touched
  add_test(NAME gpu_qa_edge COMMAND rue-gpuqa --mode edge)                       # Session interface edge cases (32 checks)
  add_test(NAME gpu_qa_det COMMAND rue-gpuqa --mode det --tokens 200)            # two runs, identical tokens and logits
  add_test(NAME gpu_qa_sparseeq COMMAND rue-gpuqa --mode sparseeq --kv 4096)     # dense plan == indexer plan while every block is selected
  add_test(NAME gpu_qa_sparseeq_small COMMAND rue-gpuqa --mode sparseeq --kv 2064)   # the same at the smallest context that reaches the indexer plan (its score buffer once was smaller than idx_select reads)
  set_tests_properties(gpu_qa_ctx gpu_qa_edge gpu_qa_det gpu_qa_sparseeq gpu_qa_sparseeq_small PROPERTIES LABELS "gpu;model" SKIP_RETURN_CODE 77 TIMEOUT 1500)
  # The edge cases compare token streams that were produced by different reading histories (a live prefix against a fresh session, a cancelled prompt read resumed,
  # a stop-token turn continued): they need the decode-step prompt read, whose arithmetic is the same on both sides. The batched read is not bit-identical to it
  # (float order, chaotic continuations: see docs/ARCHITECTURE.md, "What is verified how") and polls cancel once per chunk; its own Session-level checks are gpu_prefill_* and rue-prefillparity --mode session.
  set_tests_properties(gpu_qa_edge PROPERTIES ENVIRONMENT "RUE_PREFILL=off")
  add_test(NAME gpu_decode_feed COMMAND rue-gpuparity --mode feed --tokens 16)
  add_test(NAME gpu_decode_chained COMMAND rue-gpuparity --mode chained --tokens 64 --kv 1024)
  add_test(NAME gpu_decode_oracle COMMAND rue-gpuparity --mode oracle --tokens 512 --kv 2048)
  add_test(NAME gpu_decode_long COMMAND rue-gpuparity --mode long --kv 4096)
  add_test(NAME gpu_decode_head COMMAND rue-gpuparity --mode headcmp --tokens 256 --kv 1024)
  add_test(NAME gpu_decode_lookahead COMMAND rue-gpuparity --mode lookahead --tokens 200 --kv 1024)
  add_test(NAME gpu_decode_lookahead_gumbel COMMAND rue-gpuparity --mode lookahead --tokens 200 --kv 1024 --temp 1 --seed 7)
  # batched prompt reading: rows against decode steps, hand-over, feeds cut at other positions (first-token KL against decode steps), the oracle
  add_test(NAME gpu_prefill_rows COMMAND rue-prefillparity --mode rows --inject --n 64 --kv 1024)
  add_test(NAME gpu_prefill_rows256 COMMAND rue-prefillparity --mode rows --inject --n 256 --kv 1024)
  add_test(NAME gpu_prefill_handover COMMAND rue-prefillparity --mode handover --n 400 --gen 64 --kv 1024)
  add_test(NAME gpu_prefill_chunks COMMAND rue-prefillparity --mode chunks --kv 65536)
  # stride 16 = 33 positions of mixed512 (33 positions of mixed512); the 17-position stride-32 sample is too small a sample for the criterion "within +0.03 KL of decode on the same positions":
  # the other engines' decode changes moved decode's own KL on it from 0.077 to 0.031 (prefill itself did not move: 0.074 / 0.073)
  add_test(NAME gpu_prefill_oracle COMMAND rue-prefillparity --mode oracle --stride 16 --kv 2048)
  set_tests_properties(gpu_prefill_rows gpu_prefill_rows256 gpu_prefill_handover gpu_prefill_chunks gpu_prefill_oracle PROPERTIES LABELS "gpu;model" SKIP_RETURN_CODE 77 TIMEOUT 1500)
  set_tests_properties(gpu_decode_feed gpu_decode_chained gpu_decode_oracle gpu_decode_long gpu_decode_head gpu_decode_lookahead gpu_decode_lookahead_gumbel PROPERTIES LABELS "gpu;model" SKIP_RETURN_CODE 77 TIMEOUT 1500)
endif()

# ---- the MTP drafter: the draft block's weights / cache / shortlist (mtp_state), the draft chain and catch-up plans (mtp_plan) ----
target_sources(rue_engine PRIVATE mtp_state.cpp mtp_plan.cpp)
set_source_files_properties(mtp_state.cpp PROPERTIES COMPILE_DEFINITIONS "RUE_MTP_DATA_DIR=\"${CMAKE_CURRENT_SOURCE_DIR}/data\"")

# rue-mtpparity: feed parity of every tap of the draft block against the reference, chain parity (catch-up + draft chain vs the reference's chained draft_step), cost of the chain
# and the catch-up (label gpu + model). The kernel tests of the mtp_* kernels run through rue-kbench.
if(TARGET rue_ref)
  add_executable(rue-mtpparity mtp_parity.cpp)
  target_link_libraries(rue-mtpparity PRIVATE rue_engine rue_ref)
  target_compile_definitions(rue-mtpparity PRIVATE RUE_MTP_DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/data")
  add_test(NAME gpu_mtp_feed COMMAND rue-mtpparity --mode feed --tokens 16 --seq code)
  add_test(NAME gpu_mtp_chain COMMAND rue-mtpparity --mode chain --seq code --anchors 74:98:4 --depth 3 --kv 1024)
  add_test(NAME gpu_mtp_catchup COMMAND rue-mtpparity --mode catchup --seq code --tokens 24)
  set_tests_properties(gpu_mtp_feed gpu_mtp_chain gpu_mtp_catchup PROPERTIES LABELS "gpu;model" SKIP_RETURN_CODE 77 TIMEOUT 1500)
  foreach(k mtp_in mtp_hc_up mtp_moe_gu mtp_moe_down mtp_pick)
    add_test(NAME gpu_kernel_${k} COMMAND rue-kbench parity ${k})
    set_tests_properties(gpu_kernel_${k} PROPERTIES LABELS "gpu" TIMEOUT 600)
  endforeach()
endif()

# The DFlash2 block drafter on the card (weights + state: dflash2_gpu, recorded plans: dflash2_plan; kernels glsl/dfl_*.comp in src/kernels): parity against the CPU
# reference (src/draft), acceptance replay on the recorded captures, cost per round (label gpu + model; needs RUE_MODEL, RUE_DRAFTER_DIR and the captures of rue-dflash2-capture).
if(TARGET rue_draft)
  add_executable(rue-dflash2-gpu dflash2_gpu_main.cpp)
  target_link_libraries(rue-dflash2-gpu PRIVATE rue_engine rue_draft)
  add_test(NAME gpu_dflash2_parity COMMAND rue-dflash2-gpu parity --text code)
  add_test(NAME gpu_dflash2_accept COMMAND rue-dflash2-gpu accept --text code,think,edit)
  add_test(NAME gpu_dflash2_cost COMMAND rue-dflash2-gpu cost --reps 50)
  # the same with a requantised drafter file (tools/drafter-requantize.sh) named Qwen4-35B-A3B-DFlash2-Q5_K.gguf / -Q4_K.gguf in RUE_DRAFTER_DIR; skipped when it is not there
  add_test(NAME gpu_dflash2_accept_q5k COMMAND rue-dflash2-gpu accept --text code,think,edit --drafter-name Qwen4-35B-A3B-DFlash2-Q5_K.gguf)
  add_test(NAME gpu_dflash2_accept_q4k COMMAND rue-dflash2-gpu accept --text code,think,edit --drafter-name Qwen4-35B-A3B-DFlash2-Q4_K.gguf)
  set_tests_properties(gpu_dflash2_parity gpu_dflash2_accept gpu_dflash2_cost gpu_dflash2_accept_q5k gpu_dflash2_accept_q4k PROPERTIES LABELS "gpu;model" SKIP_RETURN_CODE 77 TIMEOUT 900)
endif()

# ---- the reference verifier (plain steps), the MTP drafter, the round loop, the exactness tests ----
target_sources(rue_engine PRIVATE verify_seq.cpp mtp_drafter.cpp dflash2_drafter.cpp)
if(TARGET rue_serve AND TARGET rue_draft)
  add_executable(rue-roundtest roundtest.cpp)
  target_link_libraries(rue-roundtest PRIVATE rue_serve rue_engine rue_draft rue_ref rue_tok)
  target_compile_definitions(rue-roundtest PRIVATE RUE_MTP_DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/data")
  # gpu_round_basic: code and think, greedy and sampled, every drafter and scripted / garbage proposals, 300 tokens (the full 700-token campaign: --mode basic --tokens 700, 9 minutes of card time)
  add_test(NAME gpu_round_basic COMMAND rue-roundtest --mode basic --prompt both --tokens 300)
  add_test(NAME gpu_round_stops COMMAND rue-roundtest --mode stops)
  add_test(NAME gpu_round_engine COMMAND rue-roundtest --mode engine)
  set_tests_properties(gpu_round_basic gpu_round_stops gpu_round_engine PROPERTIES LABELS "gpu;model" SKIP_RETURN_CODE 77 TIMEOUT 1800)
  # the drafter choice of the round loop on a fake model (no card, no model file)
  add_executable(rue_round_unit_test round_unit_test.cpp)
  target_link_libraries(rue_round_unit_test PRIVATE rue_serve rue_engine rue_draft)
  add_test(NAME round_unit COMMAND rue_round_unit_test)
  set_tests_properties(round_unit PROPERTIES LABELS unit)
endif()

# ---- the verification window: the plan of W rows, the lazy commit of the recurrent state, the accept walk (window_verify), and its exactness / cost tool ----
if(TARGET rue_tok)
  add_executable(rue-wintest win_test.cpp)
  target_link_libraries(rue-wintest PRIVATE rue_engine rue_tok)
  add_test(NAME gpu_window_cases COMMAND rue-wintest --mode cases --prompt bench)
  add_test(NAME gpu_window_features COMMAND rue-wintest --mode features --prompt bench)
  add_test(NAME gpu_window_chain_code COMMAND rue-wintest --mode chain --prompt code --tokens 2000 --kv 4096)
  add_test(NAME gpu_window_chain_think_sampled COMMAND rue-wintest --mode chain --prompt think --tokens 2000 --kv 4096 --temp 1 --seed 7)
  add_test(NAME gpu_window_cross2051 COMMAND rue-wintest --mode cross --p0 2030 --tokens 60 --kv 4096)
  add_test(NAME gpu_window_ctx8k COMMAND rue-wintest --mode cross --p0 8000 --tokens 120 --kv 8448)
  set_tests_properties(gpu_window_cases gpu_window_features gpu_window_chain_code gpu_window_chain_think_sampled gpu_window_cross2051 gpu_window_ctx8k PROPERTIES LABELS "gpu;model" SKIP_RETURN_CODE 77 TIMEOUT 1800)
  # Windows of 9 to 16 rows (the verifier's cap above its default of 8): every accept count of every width in both forms (logits form: all 248,320 logits of every committed row compared
  # bit for bit; production head: the fused head and the accept walk on the card), at the end of the bench prompt, at long contexts (2,030 / 2,040: windows cut at 2,051, 2,051: the first
  # sparse window, 8,000), chains of random windows 1..16 with greedy and sampled requests, and the K-list head (served in windows of at most 8 rows).
  add_test(NAME gpu_window_cases_wide COMMAND rue-wintest --mode cases --prompt bench --wmin 9 --wmax 16 --kv 2048)
  add_test(NAME gpu_window_cases_wide_code COMMAND rue-wintest --mode cases --prompt code --wmin 9 --wmax 16 --sparse-nacc --kv 2048)
  add_test(NAME gpu_window_cases_wide_at2030 COMMAND rue-wintest --mode cases --at 2030 --wmin 2 --wmax 16 --sparse-nacc --kv 4096)
  add_test(NAME gpu_window_cases_wide_at2040 COMMAND rue-wintest --mode cases --at 2040 --wmin 2 --wmax 16 --sparse-nacc --kv 4096)
  add_test(NAME gpu_window_cases_wide_at2051 COMMAND rue-wintest --mode cases --at 2051 --wmin 2 --wmax 16 --sparse-nacc --kv 4096)
  add_test(NAME gpu_window_cases_wide_at8000 COMMAND rue-wintest --mode cases --at 8000 --wmin 2 --wmax 16 --sparse-nacc --kv 8448)
  add_test(NAME gpu_window_cases_klist_wide COMMAND rue-wintest --mode cases --prompt bench --wmin 2 --wmax 16 --forms 2 --temp 1 --seed 7 --top-k 20 --top-p 0.95 --pres 0.5 --kv 2048)
  add_test(NAME gpu_window_chain_code_wide COMMAND rue-wintest --mode chain --prompt code --tokens 2000 --kv 4096 --chain-wlo 1 --chain-whi 16)
  add_test(NAME gpu_window_chain_code_wide_logits COMMAND rue-wintest --mode chain --prompt code --tokens 600 --kv 4096 --chain-wlo 9 --chain-whi 16 --logits)
  add_test(NAME gpu_window_chain_think_sampled_wide COMMAND rue-wintest --mode chain --prompt think --tokens 2000 --kv 4096 --temp 1 --seed 7 --chain-wlo 1 --chain-whi 16)
  add_test(NAME gpu_window_chain_klist_wide COMMAND rue-wintest --mode chain --prompt think --tokens 1000 --kv 4096 --temp 1 --seed 7 --top-k 20 --top-p 0.95 --pres 0.5 --chain-wlo 1 --chain-whi 16)
  add_test(NAME gpu_window_cross2051_wide COMMAND rue-wintest --mode cross --p0 2030 --tokens 120 --kv 4096 --chain-wlo 2 --chain-whi 16)
  add_test(NAME gpu_window_cross2051_wide_at COMMAND rue-wintest --mode cross --p0 2051 --tokens 120 --kv 4096 --chain-wlo 9 --chain-whi 16)
  add_test(NAME gpu_window_ctx8k_wide COMMAND rue-wintest --mode cross --p0 8000 --tokens 120 --kv 8448 --chain-wlo 2 --chain-whi 16)
  set_tests_properties(gpu_window_cases_wide gpu_window_cases_wide_code gpu_window_cases_wide_at2030 gpu_window_cases_wide_at2040 gpu_window_cases_wide_at2051 gpu_window_cases_wide_at8000
                       gpu_window_cases_klist_wide gpu_window_chain_code_wide gpu_window_chain_code_wide_logits gpu_window_chain_think_sampled_wide gpu_window_chain_klist_wide
                       gpu_window_cross2051_wide gpu_window_cross2051_wide_at gpu_window_ctx8k_wide PROPERTIES LABELS "gpu;model" SKIP_RETURN_CODE 77 TIMEOUT 3000)
  # the per-kernel row exactness at every column count 9..16 (tools/window/kbench_widths.sh)
  if(TARGET rue-kbench)
    add_test(NAME gpu_window_kernels_wide COMMAND ${CMAKE_SOURCE_DIR}/tools/window/kbench_widths.sh $<TARGET_FILE:rue-kbench>)
    set_tests_properties(gpu_window_kernels_wide PROPERTIES LABELS "gpu;model" SKIP_RETURN_CODE 77 TIMEOUT 3000)
  endif()
endif()

# ---- the draft block's cache written by the batched prompt read; cells against the 8-row passes, cost of the read ----
if(TARGET rue_tok AND TARGET rue_serve)
  add_executable(rue-mtpcatch mtp_catch_test.cpp)
  target_link_libraries(rue-mtpcatch PRIVATE rue_serve rue_engine rue_tok)
  target_compile_definitions(rue-mtpcatch PRIVATE RUE_MTP_DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/data")
endif()

# ---- the 8-bit attention cache against the f16 cache on the same tokens (KL and top-1 agreement of the logits; a smoke measurement of the build, not the quality study)
if(TARGET rue_tok AND TARGET rue_serve)
  add_executable(rue-kvab kv_ab_test.cpp)
  target_link_libraries(rue-kvab PRIVATE rue_serve rue_engine rue_tok)
endif()

# ---- the poison test of the batched prompt read. A chunk's workspace, the staging rows behind its rows and the sequence's not yet written
# cells are filled with zero / two finite patterns / a quiet NaN / random finite data / the leftovers of the previous read; the sequence state (and with --resid the residual after
# every block) must be bit-identical for every pattern. The text is this tree's own documents (any natural text does): docs/DESIGN.md, docs/MODEL.md and docs/FORMATS.md are TEST INPUT
# of these tests and must ship with the tree (a missing file is an error, not a skip).
if(TARGET rue_tok AND TARGET rue_serve)
  add_executable(rue-pfpoison pf_poison_test.cpp)
  target_link_libraries(rue-pfpoison PRIVATE rue_serve rue_engine rue_tok)
  set(RUE_PFPOISON_TEXT "${CMAKE_CURRENT_SOURCE_DIR}/../../docs/DESIGN.md,${CMAKE_CURRENT_SOURCE_DIR}/../../docs/MODEL.md,${CMAKE_CURRENT_SOURCE_DIR}/../../docs/FORMATS.md")
  add_test(NAME gpu_pfpoison_tails COMMAND rue-pfpoison --text ${RUE_PFPOISON_TEXT} --suite tails --n 4300)      # tail chunks of 1 .. 130 rows, alone and behind a full chunk of 4,096
  add_test(NAME gpu_pfpoison_mod16 COMMAND rue-pfpoison --text ${RUE_PFPOISON_TEXT} --suite mod16 --n 2500 --pats 0,0x7fc07fc0,0x52414e07,0x57a1e000)      # feeds that start at every position mod 16 (and mod 4), below and above 2,051, second feeds of 3 .. 150 rows
  add_test(NAME gpu_pfpoison_cross COMMAND rue-pfpoison --text ${RUE_PFPOISON_TEXT} --suite cross --n 2500)      # chunks that cross position 2,051 (dense -> indexer plan) and feeds cut around it
  add_test(NAME gpu_pfpoison_repro COMMAND rue-pfpoison --text ${RUE_PFPOISON_TEXT} --suite repro --n 5300)      # the two-feed reproducer (second feed at a position = 3 mod 4 behind a 3-row chunk: one example of the condition, which is a chunk whose last row is at an even position from 2,052 on) and its neighbours
  add_test(NAME gpu_pfpoison_resid COMMAND rue-pfpoison --text ${RUE_PFPOISON_TEXT} --suite cross --n 2500 --resid --pats 0,0x7fc07fc0,0x52414e07,0x57a1e000)   # the residual of every row after every block, too
  add_test(NAME gpu_pfpoison_parity COMMAND rue-pfpoison --text ${RUE_PFPOISON_TEXT} --suite cross --n 2500 --parity --chunk 256)   # the same on the parity layout (no aliasing of buffers), chunks of 256
  add_test(NAME gpu_pfpoison_decode COMMAND rue-pfpoison --text ${RUE_PFPOISON_TEXT} --suite decode --n 2200)       # plain decode steps (a scalar attention kernel) over 2,051: unwritten cells do not matter there either
  add_test(NAME gpu_pfpoison_right COMMAND rue-pfpoison --text ${RUE_PFPOISON_TEXT} --mode right --n 4400 --cut 4099,4400)   # leftovers do not matter (bit for bit) and the logits stay within KL 0.05 of decode steps
  # more patterns (negative zero, denormals, large, small integers, random words), tile lengths, more feeds, the snapshot path, the draft layout
  set(RUE_PFPOISON_PATS "0,0x7fc07fc0,0x80008000,0x57a1e0f1,0x57a1e000")
  add_test(NAME gpu_pfpoison_tiles COMMAND rue-pfpoison --text ${RUE_PFPOISON_TEXT} --suite grid --n 4400 --starts 4099,4100 --lens 15,16,17,31,32,33,63,64,65,127,128,129,191,192,193,255,256,257 --pats ${RUE_PFPOISON_PATS})   # second feed of every tile length +- 1 (starts 4,099: the first feed ends on an even last row; 4,100: only the second feed can show it) behind a feed ending at an odd position
  add_test(NAME gpu_pfpoison_multi COMMAND rue-pfpoison --text ${RUE_PFPOISON_TEXT} --suite multi --n 5300 --pats ${RUE_PFPOISON_PATS})   # three to six feeds
  add_test(NAME gpu_pfpoison_ngram COMMAND rue-pfpoison --text ${RUE_PFPOISON_TEXT} --suite ngram --n 400 --pats ${RUE_PFPOISON_PATS})   # the n-gram rows of block 1 across a boundary
  add_test(NAME gpu_pfpoison_snap COMMAND rue-pfpoison --text ${RUE_PFPOISON_TEXT} --mode snap --n 5400 --cases "4099,5300;2300,3000;437,4200;2051,2400;4101,5000" --pats 0,0x7fc07fc0,0x57a1e0f1,0x57a1e000)   # prefix reuse through the snapshot, on another request's cells
  add_test(NAME gpu_pfpoison_draft COMMAND rue-pfpoison --text ${RUE_PFPOISON_TEXT} --mode draft --n 5400 --cases "4099,5300;2300,3000;17,2200;4096,5300;3,2100,5300" --pats ${RUE_PFPOISON_PATS})   # the draft layout: MTP stages in the chunk plan, DFlash2 batched inject (skips without the drafter file)
  add_test(NAME gpu_pfpoison_chain COMMAND rue-pfpoison --text ${RUE_PFPOISON_TEXT} --n 5400 --cases "4099,4132,4196,4213,4341,4598;4098,4099,4163,4195,4259,4260,4517,4532,4788;2000,2033,2097,2114,2242,2499,2514,2770;100,133,197,214,342,599,614,870,2300,2333,2397;4095,4096,4097,4113,4129,4161,4225,4353,4609,4865" --pats ${RUE_PFPOISON_PATS})   # many feeds, every length one off a tile size
  add_test(NAME gpu_pfpoison_pats COMMAND rue-pfpoison --text ${RUE_PFPOISON_TEXT} --suite repro --n 5300 --pats 0,0x7c007c00,0xfc00fc00,0x7bff7bff,0x00010001,0xffffffff,0x3f800000,0x00000001,0x7f7fffff,0xbc00bc00,0x00000007)   # +-inf, largest, denormal, all-ones, f32 1.0 / denormal / largest, -1.0, a small integer
  add_test(NAME gpu_pfpoison_chunkcap COMMAND rue-pfpoison --text ${RUE_PFPOISON_TEXT} --n 2400 --chunk 16 --cases "2051,2300;2300,2301;4,2100" --pats 0,0x7fc07fc0,0x57a1e0f1,0x57a1e000)   # a chunk capacity below the 64-row warm-up plan
  add_test(NAME gpu_pfpoison_lifetime COMMAND rue-pfpoison --text ${RUE_PFPOISON_TEXT} --lifetime --n 5300 --cases "2300,2900;4099,5300" --pats 0,0x7fc07fc0,0x57a1e0f1)   # every workspace byte outside a buffer's declared lifetime is overwritten after every stage (lifetimes of the running chunk plan, laid over the workspace the superset plan's layout gave the buffers)
  # the reading kernels on pre-decoded operands and the fused write-back against the kernels that decode for themselves: every residual and the sequence state bit for bit
  add_test(NAME gpu_prefill_switches COMMAND rue-pfpoison --text ${RUE_PFPOISON_TEXT} --n 5300 --resid --cases "4096,5300;700,1300;2300,3000;513,1100" --pats 0x57a1e0f1,0x7fc07fc0 --alt RUE_PF_PRE=0,RUE_PF_FOLD=0)
  set_tests_properties(gpu_prefill_switches PROPERTIES ENVIRONMENT "RUE_PF_PRE=31;RUE_PF_FOLD=1" LABELS "gpu;model" SKIP_RETURN_CODE 77 TIMEOUT 1500)
  # controls: these must report a difference ("RESULT: FAIL" in the tool's output). They pass only on that line: any other failure (a mistyped option, a Vulkan error, an unreadable text file,
  # a crash) leaves the control red, and a missing model is a skip (exit code 77).
  add_test(NAME gpu_pfpoison_control_lifetime COMMAND rue-pfpoison --text ${RUE_PFPOISON_TEXT} --lifetime --lifetime-hit qn@L3.attn.kv --n 2400 --cases "2300,2400" --pats 0,0x7fc07fc0)   # a buffer destroyed before its reader
  add_test(NAME gpu_pfpoison_control_oldfetch COMMAND rue-pfpoison --text ${RUE_PFPOISON_TEXT} --suite repro --n 5300 --pats 0,0x57a1e0f1)   # the sparse V fetch without the guard (RUE_PF_ATTN2_ABL=256)
  set_tests_properties(gpu_pfpoison_control_oldfetch PROPERTIES ENVIRONMENT "RUE_PF_ATTN2_ABL=256")
  set_tests_properties(gpu_pfpoison_control_lifetime gpu_pfpoison_control_oldfetch PROPERTIES PASS_REGULAR_EXPRESSION "RESULT: FAIL")
  # decode, windows and heads with the decode plans' workspaces, the step buffer's unwritten words and the not yet written cells filled with NaN. These five compare two paths INSIDE one poisoned
  # process (windows against plain steps, a head against a head, look-ahead against a simple loop): a dependence on unwritten memory that both paths share would pass. The *_stream tests below
  # compare the token stream of a poisoned run with a clean run of the same command.
  set(RUE_POISON_ENV "RUE_CELL_POISON=0x7fc07fc0;RUE_PLAN_POISON=0x7fc07fc0;RUE_STEP_POISON=0x7fc07fc0")
  add_test(NAME gpu_window_cases_poison COMMAND rue-wintest --mode cases --prompt code)
  add_test(NAME gpu_window_cross_poison COMMAND rue-wintest --mode cross --p0 2030 --tokens 60 --kv 4096)
  add_test(NAME gpu_window_chain_sampled_poison COMMAND rue-wintest --mode chain --prompt think --tokens 2000 --kv 4096 --temp 1 --seed 7)
  add_test(NAME gpu_window_cases_wide_poison COMMAND rue-wintest --mode cases --prompt code --wmin 9 --wmax 16 --kv 2048)
  add_test(NAME gpu_window_cases_wide_at2051_poison COMMAND rue-wintest --mode cases --at 2051 --wmin 2 --wmax 16 --sparse-nacc --kv 4096)
  add_test(NAME gpu_window_cross_wide_poison COMMAND rue-wintest --mode cross --p0 2030 --tokens 120 --kv 4096 --chain-wlo 2 --chain-whi 16)
  add_test(NAME gpu_window_chain_wide_poison COMMAND rue-wintest --mode chain --prompt think --tokens 2000 --kv 4096 --temp 1 --seed 7 --chain-wlo 1 --chain-whi 16)
  add_test(NAME gpu_decode_head_poison COMMAND rue-gpuparity --mode headcmp --tokens 256 --kv 1024)
  add_test(NAME gpu_decode_lookahead_gumbel_poison COMMAND rue-gpuparity --mode lookahead --tokens 200 --kv 1024 --temp 1 --seed 7)
  set_tests_properties(gpu_window_cases_wide_poison gpu_window_cases_wide_at2051_poison gpu_window_cross_wide_poison gpu_window_chain_wide_poison PROPERTIES ENVIRONMENT "${RUE_POISON_ENV}" LABELS "gpu;model" SKIP_RETURN_CODE 77 TIMEOUT 3000)
  set_tests_properties(gpu_window_cases_poison gpu_window_cross_poison gpu_window_chain_sampled_poison gpu_decode_head_poison gpu_decode_lookahead_gumbel_poison PROPERTIES ENVIRONMENT "${RUE_POISON_ENV}" LABELS "gpu;model" SKIP_RETURN_CODE 77 TIMEOUT 1500)
  # The token stream of rue-gpuparity --mode bench (700 greedy / sampled tokens at a context of 16,384 cells) with the three decode-side poison switches against the same run without them:
  # the fnv1a must be equal, and the poisoned run must prove that every switch reached the memory it poisons (a count of words that still hold the pattern, above zero; cmake/RuePoisonCompare.cmake).
  # Settings: a quiet NaN (f32, f16 and bf16) everywhere; negative zero as f16 pairs / a denormal as f32 in the plan workspace and the cells, all ones in the step slots.
  if(TARGET rue-gpuparity)
    set(RUE_STREAM_SETS "RUE_CELL_POISON=0x7fc07fc0|RUE_PLAN_POISON=0x7fc07fc0|RUE_STEP_POISON=0x7fc07fc0#RUE_CELL_POISON=0x80008000|RUE_PLAN_POISON=0x80008000|RUE_STEP_POISON=0xffffffff")
    foreach(form greedy:--tokens|700|--kv|16384 sampled:--tokens|700|--kv|16384|--temp|1|--seed|7 topk:--tokens|700|--kv|16384|--temp|1|--seed|7|--top-k|20|--top-p|0.9)
      string(REPLACE ":" ";" parts "${form}")
      list(GET parts 0 form_name)
      list(GET parts 1 form_args)
      add_test(NAME gpu_decode_stream_${form_name}_poison
               COMMAND ${CMAKE_COMMAND} -DEXE=$<TARGET_FILE:rue-gpuparity> "-DRUN_ARGS=--mode|bench|${form_args}" "-DPOISON_SETS=${RUE_STREAM_SETS}" -P ${CMAKE_SOURCE_DIR}/cmake/RuePoisonCompare.cmake)
      set_tests_properties(gpu_decode_stream_${form_name}_poison PROPERTIES LABELS "gpu;model" SKIP_REGULAR_EXPRESSION "SKIP:" TIMEOUT 1500)
    endforeach()
  endif()
  set_tests_properties(gpu_pfpoison_chain gpu_pfpoison_pats gpu_pfpoison_chunkcap gpu_pfpoison_lifetime gpu_pfpoison_control_lifetime gpu_pfpoison_control_oldfetch PROPERTIES LABELS "gpu;model" SKIP_RETURN_CODE 77 TIMEOUT 1500)
  set_tests_properties(gpu_pfpoison_tails gpu_pfpoison_mod16 gpu_pfpoison_cross gpu_pfpoison_repro gpu_pfpoison_resid gpu_pfpoison_parity gpu_pfpoison_decode gpu_pfpoison_right
                       gpu_pfpoison_tiles gpu_pfpoison_multi gpu_pfpoison_ngram gpu_pfpoison_snap gpu_pfpoison_draft PROPERTIES LABELS "gpu;model" SKIP_RETURN_CODE 77 TIMEOUT 1500)
endif()

# ---- the compressed attention caches (--kv, kv_cache.hpp) ------------------------------------------------------------------------------------------
# The card suites that read or write the sequence state run a second time with RUE_KV=q8-norot (the 8-bit cache without the rotation: the stored values are the model's own, so the tests that compare
# them with an oracle still hold) as `q8_gpu_<name>` (the f16 gate selects `^gpu_`, the 8-bit gate `^q8_gpu_`; same exclusions: -E 'wide|_q4k|_q5k'). A test with its own tolerance for the cache (the comparison
# of two reads that quantise slightly different float values) says so in its tool (gpu_prefill_parity.cpp). The rotated formats (q8, q8q4, nvfp4) store rotated values: the tests that are about
# consistency (prefill against decode, windows against plain steps, poison) run for them as `kvf_<format>_...` below.
get_property(_rue_tests DIRECTORY PROPERTY TESTS)
set(_q8_clones "")
foreach(_t ${_rue_tests})
  if(_t MATCHES "^gpu_(decode|qa|round|mtp|window|prefill|pfpoison)" AND NOT _t STREQUAL "gpu_qa_ctx" AND NOT _t MATCHES "^gpu_pfpoison_control")
    get_property(_text GLOBAL PROPERTY RUE_CMD_${_t})
    string(APPEND _q8_clones "_add_test(NAME q8_${_t} COMMAND${_text})\n")
    list(APPEND _q8_names ${_t})
  endif()
endforeach()
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/q8_tests.cmake" "${_q8_clones}")
include("${CMAKE_CURRENT_BINARY_DIR}/q8_tests.cmake")
foreach(_t ${_q8_names})
  set(_env "RUE_KV=q8-norot")
  get_test_property(${_t} ENVIRONMENT _e)
  if(_e)
    set(_env "${_e};RUE_KV=q8-norot")
  endif()
  set_tests_properties(q8_${_t} PROPERTIES ENVIRONMENT "${_env}")
  foreach(_p LABELS SKIP_RETURN_CODE SKIP_REGULAR_EXPRESSION PASS_REGULAR_EXPRESSION TIMEOUT)
    get_test_property(${_t} ${_p} _v)
    if(_v)
      set_tests_properties(q8_${_t} PROPERTIES ${_p} "${_v}")
    endif()
  endforeach()
endforeach()

# a 131,072-cell context: prompt reading over 65,536 tokens in chunks, decode and verification windows near the end of the cache, poison at large positions.
if(TARGET rue-wintest AND TARGET rue-pfpoison)
  # windows (widths 2 .. 8, the default: the wide plans of --window-rows 16 crash the shader compiler of this Mesa, with the f16 cache and v1.2.0 as well: the 'wide' tests are outside the gate) against
  # plain steps, bit for bit, from position 70,000 (past the 16,384-block limit of the 16-score idx_select) and from 131,000 (the last 72 cells). The context is read with decode steps (about 260 tokens
  # per second), so the two long ones take 5 and 9 minutes before the windows start.
  add_test(NAME q8_gpu_kv128k_window_p70000 COMMAND rue-wintest --mode cross --p0 70000 --tokens 120 --kv 131072)
  add_test(NAME q8_gpu_kv128k_window_p131000 COMMAND rue-wintest --mode cross --p0 131000 --tokens 64 --kv 131072)
  add_test(NAME q8_gpu_kv128k_window_p131000_poison COMMAND rue-wintest --mode cross --p0 131000 --tokens 64 --kv 131072)
  set_tests_properties(q8_gpu_kv128k_window_p131000_poison PROPERTIES ENVIRONMENT "${RUE_POISON_ENV};RUE_KV=q8-norot")
  set_tests_properties(q8_gpu_kv128k_window_p70000 q8_gpu_kv128k_window_p131000 PROPERTIES ENVIRONMENT "RUE_KV=q8-norot")
  # prompt reading of 131,000 tokens (chunks of 4,096: positions 65,536 .. 131,000 are read by chunks whose sparse attention selects from up to 32,768 blocks) with the workspace and the unwritten cells
  # poisoned by two patterns and left stale: the sequence state from position 125,000 on (the cells, pooled keys, rings, recurrent states) must be bit-identical
  add_test(NAME q8_gpu_kv128k_pfpoison COMMAND rue-pfpoison --text ${RUE_PFPOISON_TEXT} --n 131000 --kv 131072 --cap-from 125000 --cases "65000,131000;127000,131000"
           --pats 0,0x7fc07fc0,0x57a1e0f1)
  set_tests_properties(q8_gpu_kv128k_pfpoison PROPERTIES ENVIRONMENT "RUE_KV=q8-norot")
  set_tests_properties(q8_gpu_kv128k_window_p70000 q8_gpu_kv128k_window_p131000 q8_gpu_kv128k_window_p131000_poison q8_gpu_kv128k_pfpoison PROPERTIES LABELS "gpu;model" SKIP_RETURN_CODE 77 TIMEOUT 3000)
  # the same four with the f16 cache (the default): the lossless cache serves 131,072 cells since this version
  add_test(NAME gpu_kv128k_window_p70000 COMMAND rue-wintest --mode cross --p0 70000 --tokens 120 --kv 131072)
  add_test(NAME gpu_kv128k_window_p131000 COMMAND rue-wintest --mode cross --p0 131000 --tokens 64 --kv 131072)
  add_test(NAME gpu_kv128k_window_p131000_poison COMMAND rue-wintest --mode cross --p0 131000 --tokens 64 --kv 131072)
  set_tests_properties(gpu_kv128k_window_p131000_poison PROPERTIES ENVIRONMENT "${RUE_POISON_ENV}")
  add_test(NAME gpu_kv128k_pfpoison COMMAND rue-pfpoison --text ${RUE_PFPOISON_TEXT} --n 131000 --kv 131072 --cap-from 125000 --cases "65000,131000;127000,131000"
           --pats 0,0x7fc07fc0,0x57a1e0f1)
  set_tests_properties(gpu_kv128k_window_p70000 gpu_kv128k_window_p131000 gpu_kv128k_window_p131000_poison gpu_kv128k_pfpoison PROPERTIES LABELS "gpu;model" SKIP_RETURN_CODE 77 TIMEOUT 3000)
  # the rotated formats: windows against plain steps at 131,000 and the poison test of the long prompt read (`ctest -R '^kvf_'`)
  foreach(_f q8 q8q4 nvfp4)
    add_test(NAME kvf_${_f}_kv128k_window_p131000 COMMAND rue-wintest --mode cross --p0 131000 --tokens 64 --kv 131072)
    add_test(NAME kvf_${_f}_kv128k_pfpoison COMMAND rue-pfpoison --text ${RUE_PFPOISON_TEXT} --n 131000 --kv 131072 --cap-from 125000 --cases "65000,131000;127000,131000" --pats 0,0x7fc07fc0,0x57a1e0f1)
    set_tests_properties(kvf_${_f}_kv128k_window_p131000 kvf_${_f}_kv128k_pfpoison PROPERTIES ENVIRONMENT "RUE_KV=${_f}" LABELS "gpu;model" SKIP_RETURN_CODE 77 TIMEOUT 3000)
  endforeach()
endif()
if(TARGET rue-wintest AND TARGET rue-prefillparity AND TARGET rue-mtpparity)
  # short consistency tests of the rotated formats: prefill against decode steps, windows against plain steps across the dense / indexer border and at 8,000, the draft block's catch-up
  foreach(_f q8 q8q4 nvfp4 f16-rot)
    add_test(NAME kvf_${_f}_prefill_rows256 COMMAND rue-prefillparity --mode rows --inject --n 256 --kv 1024)
    add_test(NAME kvf_${_f}_window_cross2051 COMMAND rue-wintest --mode cross --p0 2030 --tokens 60 --kv 4096)
    add_test(NAME kvf_${_f}_window_ctx8k COMMAND rue-wintest --mode cross --p0 8000 --tokens 120 --kv 8448)
    add_test(NAME kvf_${_f}_mtp_catchup COMMAND rue-mtpparity --mode catchup --seq code --tokens 24)
    set_tests_properties(kvf_${_f}_prefill_rows256 kvf_${_f}_window_cross2051 kvf_${_f}_window_ctx8k kvf_${_f}_mtp_catchup PROPERTIES ENVIRONMENT "RUE_KV=${_f}" LABELS "gpu;model" SKIP_RETURN_CODE 77 TIMEOUT 1500)
  endforeach()
endif()
