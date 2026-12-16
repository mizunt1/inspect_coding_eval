from inspect_ai import eval
from simpleqa import simpleqa

eval(simpleqa(),
     #model="hf/google/gemma-3-4b-it"           
     model="hf/meta-llama/Llama-3.1-8B-Instruct"
     )
