# --------------------------------------------------------------------------------
# - share
# --------------------------------------------------------------------------------
# corpus: things, things_category, wordnet, wn_noun, wn_verb, wn_adj, wn_adv, simlex999, mturk771
# split: support, query
python -m exps.run reverse_dictionary --module=share --command=load_dataset \
--corpus=things --split=support --split_ratio=0 --word_as_desc=False --reload=True


# --------------------------------------------------------------------------------
# - probe concept
# --------------------------------------------------------------------------------
# llama3_70b,llama3_8b,falcon_7b,gemma2_9b,mistral0v3_7b,opt_6b7,pythia_6b9,qwen2_7b,olmo1v7_7b,neo_7b
# llama3_70b,llama3_8b,llama_13b,llama_7b,llama2_13b,llama2_7b,
# falcon_7b,falcon_11b,gemma_2b,gemma_7b,gemma2_2b,gemma2_9b,mistral0v3_7b,mistral0v1_8x7b,phi1v5,phi2,
# opt_350m,opt_1b3,opt_2b7,opt_6b7,
# pythia_70m,pythia_160m,pythia_410m,pythia_1b,pythia_1b4,pythia_2b8,pythia_6b9,pythia_12b,pythia_6b9_256s,
# pythia_6b9_512s,pythia_6b9_1000s,pythia_6b9_2000s,pythia_6b9_4000s,pythia_6b9_8000s,pythia_6b9_16000s,
# pythia_6b9_24000s,pythia_6b9_32000s,pythia_6b9_48000s,pythia_6b9_64000s,pythia_6b9_96000s,pythia_6b9_128000s,
# qwen1v5_0b5,qwen1v5_1b8,qwen1v5_4b,qwen1v5_7b,qwen2_0b5,qwen2_1b5,qwen2_7b,
# olmo_1b,olmo1v7_7b,olmo1v7_7b_4b,olmo1v7_7b_20b,olmo1v7_7b_41b,olmo1v7_7b_83b,olmo1v7_7b_150b,olmo1v7_7b_301b,
# olmo1v7_7b_528b,olmo1v7_7b_825b,olmo1v7_7b_1203b,olmo1v7_7b_1802b,
# neo_7b,neo_7b_20b97,neo_7b_41b94,neo_7b_83b89,neo_7b_157b29,neo_7b_251b66,neo_7b_387b97,neo_7b_524b29,
# neo_7b_681b57,neo_7b_723b52,
# --model=llama3_70b --gpu_memory_threshold=72528 --nproc=1 --ngpus=2 \
# --task=d2w,w2w,ld2w
# --s_corpus=things,wordnet
# --q_corpus=things,things_all,things_gpt,things_category,things_plus_category,wordnet,wn_noun,wn_verb,wn_adj,wn_adv,simlex999, mturk771
# --baseline=None,random,mismatch,shuffle-30,shuffle-60,shuffle-100
# --n_demos=1,3,6,12,24,48,72,96,120
# * embed concept
python -m exps.run reverse_dictionary --module=probe_concept --command=embed_concept \
--model=llama3_70b --gpu_memory_threshold=72528 --nproc=1 --ngpus=2 \
--task=d2w --s_corpus=things --q_corpus=things_plus_category --baseline=None --n_demos=1,3,6,12,24,48,72 --n_queries=0 --n_runs=5
# * concept inference accuracy
python -m exps.run reverse_dictionary --module=probe_concept --command=concept_inference_accuracy \
--model=llama3_70b --nproc=1 --ngpus=0 \
--task=d2w --s_corpus=things --q_corpus=things --baseline=None --n_demos=24 --n_queries=0 --n_runs=1

# --------------------------------------------------------------------------------
# - probe relation
# --------------------------------------------------------------------------------
# --corpus=things,things_all
# --label=proxy,random,shuffle,nn
# * examine relation
python -m exps.run reverse_dictionary --module=probe_concept --command=examine_relation \
--model=llama3_70b --gpu_memory_threshold=72528 --nproc=1 --ngpus=2 \
--task=d2w --corpus=things --label=word --n_demos=1,3,6,12,24,48,72,96,120 --n_queries=0 --n_runs=5
# * vary context inference accuracy
python -m exps.run reverse_dictionary --module=probe_concept --command=varctx_inference_accuracy \
--model=llama3_70b --nproc=1 --ngpus=0 \
--task=d2w --corpus=things --label=proxy --n_demos=1 --n_queries=0 --n_runs=5 --match=synonyms

# --------------------------------------------------------------------------------
# - recover knowledge
# --------------------------------------------------------------------------------
# * semantic projection
python -m exps.run reverse_dictionary --module=recover_knowledge --command=project_semantic \
--model=llama3_70b --gpu_memory_threshold=72528 --nproc=1 --ngpus=2 \
--task=d2w --label=digital
