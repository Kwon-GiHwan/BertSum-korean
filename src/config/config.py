import json
import argparse

def load_config(config_path='src/config/config.json'):
    with open(config_path, 'r') as f:
        config = json.load(f)

    args = argparse.Namespace()
    args.__dict__.update(config)

    return args

if __name__ == '__main__':
    args = load_config()
    print(args)
