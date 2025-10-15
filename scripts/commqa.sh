# llama3_70b,llama3_8b,llama_13b,llama_7b,llama2_13b,llama2_7b,
# falcon_7b,gemma2_2b,gemma2_9b,mistral0v3_7b,mistral0v1_8x7b,phi1v5,phi2,
# opt_350m,opt_1b3,opt_2b7,opt_6b7,
# pythia_70m,pythia_160m,pythia_410m,pythia_1b,pythia_1b4,pythia_2b8,pythia_6b9,pythia_12b,pythia_6b9_256s,
# pythia_6b9_512s,pythia_6b9_1000s,pythia_6b9_2000s,pythia_6b9_4000s,pythia_6b9_8000s,pythia_6b9_16000s,
# pythia_6b9_24000s,pythia_6b9_32000s,pythia_6b9_48000s,pythia_6b9_64000s,pythia_6b9_96000s,pythia_6b9_128000s,
# qwen1v5_0b5,qwen1v5_1b8,qwen1v5_4b,qwen1v5_7b,qwen2_0b5,qwen2_1b5,qwen2_7b,
# olmo_1b,olmo1v7_7b,olmo1v7_7b_4b,olmo1v7_7b_20b,olmo1v7_7b_41b,olmo1v7_7b_83b,olmo1v7_7b_150b,olmo1v7_7b_301b,
# olmo1v7_7b_528b,olmo1v7_7b_825b,olmo1v7_7b_1203b,olmo1v7_7b_1802b,
# neo_7b,neo_7b_20b97,neo_7b_41b94,neo_7b_83b89,neo_7b_157b29,neo_7b_251b66,neo_7b_387b97,neo_7b_524b29,
# neo_7b_681b57,neo_7b_723b52
# arce,arcc,boolq,csqa,hellaswag,openbookqa,piqa,winogrande
# --model=llama3_70b --gpu_memory_threshold=72528 --nproc=1 --ngpus=2 \
# --model=llama3_8b,llama_13b,llama_7b,llama2_13b,llama2_7b --gpu_memory_threshold=20528 --nproc=1 --ngpus=1 \
# --corpus=arce

python -m exps.run commqa --command=calc_probability \
--model=neo_7b_524b29 --gpu_memory_threshold=20528 --nproc=1 --ngpus=1 \
--corpus=arce,arcc,boolq,csqa,hellaswag,openbookqa,piqa,winogrande

python -m exps.run commqa --command=eval_accuracy \
--model=llama3_70b,llama3_8b,llama_13b,llama_7b,llama2_13b,llama2_7b,falcon_7b,gemma2_2b,gemma2_9b,mistral0v3_7b,mistral0v1_8x7b,phi1v5,phi2,opt_350m,opt_1b3,opt_2b7,opt_6b7,pythia_70m,pythia_160m,pythia_410m,pythia_1b,pythia_1b4,pythia_2b8,pythia_6b9,pythia_12b,pythia_6b9_256s,pythia_6b9_512s,pythia_6b9_1000s,pythia_6b9_2000s,pythia_6b9_4000s,pythia_6b9_8000s,pythia_6b9_16000s,pythia_6b9_24000s,pythia_6b9_32000s,pythia_6b9_48000s,pythia_6b9_64000s,pythia_6b9_96000s,pythia_6b9_128000s,qwen1v5_0b5,qwen1v5_1b8,qwen1v5_4b,qwen1v5_7b,qwen2_0b5,qwen2_1b5,qwen2_7b,olmo_1b,olmo1v7_7b,olmo1v7_7b_4b,olmo1v7_7b_20b,olmo1v7_7b_41b,olmo1v7_7b_83b,olmo1v7_7b_150b,olmo1v7_7b_301b,olmo1v7_7b_528b,olmo1v7_7b_825b,olmo1v7_7b_1203b,olmo1v7_7b_1802b,neo_7b,neo_7b_20b97,neo_7b_41b94,neo_7b_83b89,neo_7b_157b29,neo_7b_251b66,neo_7b_387b97,neo_7b_524b29,neo_7b_681b57,neo_7b_723b52 --nproc=1 --ngpus=0 \
--corpus=arce,arcc,boolq,csqa,hellaswag,openbookqa,piqa,winogrande 


