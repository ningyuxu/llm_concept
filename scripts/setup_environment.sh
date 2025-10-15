# --------------------------------------------------------------------------------
# * corpus
# --------------------------------------------------------------------------------
# things
python -m exps.run data --module=corpus --corpus=things --func=things_corpus
python -m exps.run data --module=corpus --corpus=things --func=things_triplet_corpus --size=1k
python -m exps.run data --module=corpus --corpus=things --func=things_gpt_descriptions
python -m exps.run data --module=corpus --corpus=things --func=things_category_members --sort=False
python -m exps.run data --module=corpus --corpus=things --func=things_categories
python -m exps.run data --module=corpus --corpus=things --func=things_plus_categories
# wordnet
python -m exps.run data --module=corpus --corpus=wordnet --func=wordnet_corpus --reload=True
python -m exps.run data --module=corpus --corpus=wordnet --func=wordnet_corpus_by_word --word=dog --pos=NOUN
python -m exps.run data --module=corpus --corpus=wordnet --func=wordnet_synset_by_word --word=dog --pos=NOUN
python -m exps.run data --module=corpus --corpus=wordnet --func=wordnet_corpus_by_tree --word=dog --pos=NOUN --depth=1
python -m exps.run data --module=corpus --corpus=wordnet --func=wordnet_corpus_augmented --reload=True
# concreteness
python -m exps.run data --module=corpus --corpus=concreteness --func=concreteness_corpus
python -m exps.run data --module=corpus --corpus=concreteness --func=concreteness_lookup_table --reload=True
# age of acquisition
python -m exps.run data --module=corpus --corpus=aoa --func=aoa_corpus
python -m exps.run data --module=corpus --corpus=aoa --func=aoa_lookup_table --reload=True
# simlex999
python -m exps.run data --module=corpus --corpus=simlex999
# mturk771
python -m exps.run data --module=corpus --corpus=mturk771
# semantic projection
python -m exps.run data --module=corpus --corpus=semproj --func=semproj_features
python -m exps.run data --module=corpus --corpus=semproj --func=semproj_categories
# arc
python -m exps.run data --module=corpus --corpus=arc --difficulty=easy --split=test 
python -m exps.run data --module=corpus --corpus=arc --difficulty=challenge --split=test 
# boolq
python -m exps.run data --module=corpus --corpus=boolq --split=dev
# csqa
python -m exps.run data --module=corpus --corpus=csqa --split=test
# hellaswag
python -m exps.run data --module=corpus --corpus=hellaswag --split=dev
# openbookqa
python -m exps.run data --module=corpus --corpus=openbookqa --split=test
# piqa
python -m exps.run data --module=corpus --corpus=piqa --split=dev
# winogrande
python -m exps.run data --module=corpus --corpus=winogrande --split=test

# --------------------------------------------------------------------------------
# * dataset
# --------------------------------------------------------------------------------
# things
python -m exps.run data --module=dataset --dataset=things --func=load_things_dataset
python -m exps.run data --module=dataset --dataset=things --func=load_things_triplet_dataset
python -m exps.run data --module=dataset --dataset=things --func=load_things_nc_1k_dataset
python -m exps.run data --module=dataset --dataset=things --func=load_things_category_dataset
python -m exps.run data --module=dataset --dataset=things --func=load_things_plus_category_dataset
python -m exps.run data --module=dataset --dataset=things --func=load_things_gpt_dataset
# wordnet
python -m exps.run data --module=dataset --dataset=wordnet --func=load_wordnet_dataset \
--pos=None --concrete_l=0 --concrete_r=5 --zipf_l=0 --zipf_r=8 --aoa_l=0 --aoa_r=30 --reload=False
# simlex999
python -m exps.run data --module=dataset --dataset=simlex999 --func=load_simlex999_dataset
# mturk771
python -m exps.run data --module=dataset --dataset=mturk771 --func=load_mturk771_dataset

