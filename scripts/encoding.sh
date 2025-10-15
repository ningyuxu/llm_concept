# --------------------------------------------------------------------------------
# - mapping LLM-derived conceptual representations onto neural activity patterns in the brain
# --------------------------------------------------------------------------------
# * encoding
python -m exps.run encoding --lab=encoding --func=things --model=llama3_70b --nproc=1 --ngpus=1

# --------------------------------------------------------------------------------
# - variance partitioning
# --------------------------------------------------------------------------------
# specify the baseline model in exps/encoding/config.yaml (var_part.ortho_model.name)
# specify whether to reduce the dimensions of LLM-derived conceptual representations (matching the baseline model)
# in exps/encoding/config.yaml (var_part.dim_reduction)
# * variance partitioning
# variance partitioning based on full–reduced model comparisons (the primary method reported in the main text, without orthogonalization)
python -m exps.run encoding --lab=varpart --func=things_comp --model=llama3_70b --nproc=1 --ngpus=1
# a complementary method of variance partitioning that employs orthogonalization to remove shared variance
python -m exps.run encoding --lab=varpart --func=things --model=llama3_70b --nproc=1 --ngpus=1

# * analyze results
python -m exps.run encoding --lab=var_ana --func=things --model=llama3_70b --nproc=1 --ngpus=1

# --------------------------------------------------------------------------------
# - regression analysis (predicting the similarity embedding based on LLM-derived representations)
# --------------------------------------------------------------------------------
python -m exps.run encoding --lab=sim_reg --func=things --model=llama3_70b --nproc=1 --ngpus=1

# --------------------------------------------------------------------------------
# - calculate noise ceilings
# --------------------------------------------------------------------------------
python -m exps.run encoding --lab=calc_nc --func=things --nproc=1 --ngpus=0
