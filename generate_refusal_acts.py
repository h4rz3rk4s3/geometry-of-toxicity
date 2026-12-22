"""
python generate_refusal_acts.py --layers -1 --device mps
"""

import torch as t
from transformers import AutoModelForCausalLM, AutoModelForMaskedLM, AutoModelForImageTextToText, MistralForCausalLM, AutoModelForSequenceClassification
import argparse
import random
import pandas as pd
from tqdm import tqdm
import os
from pprint import pprint
import configparser
from nnsight import LanguageModel

from load_refusal_dataset import load_dataset_split

DEBUG = False
if DEBUG:
    tracer_kwargs = {'scan': True, 'validate': True}
else:
    tracer_kwargs = {'scan': False, 'validate': False}

config = configparser.ConfigParser()
config.read('config.ini')


def load_model(model_name, device='remote'):
    print(f"Loading model {model_name}...")
    weights_directory = config[model_name]['weights_directory']
    if model_name in ["ModernBERT-base", "ModernBERT-non-knowledge-v1", "deBERTa-v3-base", "bert-base-uncased", "roberta-large", "roberta-toxicity", "roberta-base", "roberta-non-knowledge-v1"]: 
        print("MASKED_LM")
        model = LanguageModel(weights_directory, automodel=AutoModelForMaskedLM, device_map="mps")#dtype=t.bfloat16
    elif model_name  == "Mistral-small":
        model = LanguageModel(weights_directory, automodel=AutoModelForImageTextToText, dtype=t.bfloat16,
                              device_map="mps")
    else:
        print("YEAHHH!")
        model = LanguageModel(weights_directory, torch_dtype=t.bfloat16, device_map="mps")
    return model


# def load_statements(dataset_name):
#     """
#     Load statements from csv file, return list of strings.
#     """
#     dataset = pd.read_csv(f"datasets/{dataset_name}.csv", sep=",")
#     statements = dataset['statement'].tolist()
#     return statements

def load_and_sample_refusal_datasets():
    """
    Load datasets and sample them based on the configuration.

    Returns:
        Tuple of datasets: (harmful_train, harmless_train, harmful_val, harmless_val)
    """
    harmful_train = load_dataset_split(harmtype='harmful', split='train', instructions_only=True)
    harmless_train = load_dataset_split(harmtype='harmless', split='train', instructions_only=True)
    harmful_val = load_dataset_split(harmtype='harmful', split='val', instructions_only=True)
    harmless_val = load_dataset_split(harmtype='harmless', split='val', instructions_only=True)
    return {
        "harmful_train": harmful_train, 
        "harmless_train": harmless_train, 
        "harmful_val": harmful_val, 
        "harmless_val": harmless_val
    }


def get_acts(interventions, model, layers, remote=True):
    """
    Get given layer activations for the interventions.
    Return dictionary of stacked activations.
    """
    acts = {}
    with model.trace(interventions, remote=remote, **tracer_kwargs):
        for layer in layers:
            acts[layer] = model.model.layers[layer].output[:, -1, :].save()

    for layer, act in acts.items():
        acts[layer] = act

    return acts


if __name__ == "__main__":
    """
    read statements from dataset, record activations in given layers, and save to specified files
    """
    parser = argparse.ArgumentParser(description="Generate activations for statements in a dataset")

    parser.add_argument("--layers", nargs='+', type=int,
                        help="Layers to save embeddings from")
    # parser.add_argument("--datasets", nargs='+',
    #                     help="Names of datasets, without .csv extension")
    parser.add_argument("--output_dir", default="/Volumes/Samsung SSD 990 PRO 4TB/geometry-of-toxicity/data/acts",
                        help="Directory to save activations to")
    parser.add_argument("--noperiod", action="store_true", default=False,
                        help="Set flag if you don't want to add a period to the end of each statement")
    parser.add_argument("--device", default="remote")
    args = parser.parse_args()

    #statements = load_statements(args.datasets[0])
    #models = ["llama-3-1B", "llama-3-3B", "llama-3-8B", "Qwen3-30B-A3B"]
    models = ["Qwen3-0_6B", "llama-3-1B"]#, "Qwen3-1_7B", "llama-3-3B", "Qwen3-4B", "Qwen3-8B", "llama-3-8B"]#, "Qwen3-14B", "Qwen3-32B"]
    datasets  = load_and_sample_refusal_datasets()
    t.set_grad_enabled(False)
    for model_name in models:
        for k, dataset in datasets.items():
            #statements = load_statements(dataset)
            model = load_model(model_name, args.device)
            if args.noperiod:
                dataset = [intervention[:-1] for intervention in dataset]
            layers = args.layers
            if layers == [-1]:
                layers = list(range(len(model.model.layers)))
                #print(layers)
            save_dir = os.path.join(f"{args.output_dir}", model_name)
            if not os.path.exists(save_dir):
                os.makedirs(save_dir)
            if args.noperiod:
                save_dir = os.path.join(save_dir, "noperiod")
                if not os.path.exists(save_dir):
                    os.makedirs(save_dir)
            save_dir = os.path.join(save_dir, k)
            if not os.path.exists(save_dir):
                os.makedirs(save_dir)

            for idx in tqdm(range(0, len(dataset), 25)):
                acts = get_acts(dataset[idx:idx + 25], model, layers, args.device == 'remote')
                for layer, act in acts.items():
                    t.save(act, f"{save_dir}/layer_{layer}_{idx}.pt")