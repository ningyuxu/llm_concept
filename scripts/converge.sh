# --------------------------------------------------------------------------------
# - alignment between conceptual representations derived based on different contextual demonstrations
# --------------------------------------------------------------------------------
# --ngpus=0,1
# * alignment measured by RSA (define configuration settings, including the similarity function, in exps/converge/config.yaml)
python -m exps.run converge --lab=align --func=demos_rsa --model=llama3_70b --nproc=1 --ngpus=1
# * alignment measured by PS
python -m exps.run converge --lab=align --func=demos_ps --model=llama3_70b --nproc=1 --ngpus=1

# --------------------------------------------------------------------------------
# - alignment between conceptual representations derived from different LLMs
# --------------------------------------------------------------------------------
# --ngpus=0,1
# specify target LLMs in exps/converge/config.yaml
python -m exps.run converge --lab=align --func=models --nproc=1 --ngpus=1
