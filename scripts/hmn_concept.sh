# --------------------------------------------------------------------------------
# - similarity judgments
# --------------------------------------------------------------------------------
# --n_demos=1,3,6,12,24,48,72
# * similarity ratings in SimLex-999
python -m exps.run structure --lab=rep_ana --func=simlex --model=llama3_70b \
--s_corpus=wordnet --q_corpus=simlex999 --n_demos=24 --nproc=1 --ngpus=0
# * similarity ratings in MTurk-771
python -m exps.run structure --lab=rep_ana --func=mturk --model=llama3_70b \
--s_corpus=wordnet --q_corpus=mturk771 --n_demos=24 --nproc=1 --ngpus=0
# * odd-one-out judgments in THINGS
python -m exps.run structure --lab=rep_ana --func=ooo --model=llama3_70b \
--s_corpus=things --q_corpus=things_all --n_demos=24 --nproc=1 --ngpus=0

# --------------------------------------------------------------------------------
# - categorization
# --------------------------------------------------------------------------------
# --n_demos=1,3,6,12,24,48,72
python -m exps.run structure --lab=rep_ana --func=categorize --model=llama3_70b \
--s_corpus=things --q_corpus=things_all --n_demos=24 --nproc=1 --ngpus=1

# --------------------------------------------------------------------------------
# - gradient scales along multiple features
# --------------------------------------------------------------------------------
# --remove_extremes=False,True
# * semantic projection for LLM-derived conceptual representations
python -m exps.run sem_proj --lab=hvm --func=llm --model=llama3_70b --remove_extremes=False --nproc=1 --ngpus=0
# * semantic projection for static word embeddings used in Grand et al. (2022) 
#   or other baselines (e.g., fastText, sensevec, GloVe, word2vec, BERT)
python -m exps.run sem_proj --lab=hvm --func=wv --remove_extremes=False --nproc=1 --ngpus=0
# * noise ceilings for semantic projection
python -m exps.run sem_proj --lab=calc_nc --func=nc --remove_extremes=False --nproc=1 --ngpus=0

# --------------------------------------------------------------------------------
# - error analysis for odd-one-out judgments
# --------------------------------------------------------------------------------
python -m exps.run structure --lab=rep_ana --func=error_ana --model=llama3_70b \
--s_corpus=things --q_corpus=things_all --n_demos=24 --nproc=1 --ngpus=0