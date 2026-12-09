import json
import re
import os

with open('non_invasive_fusion/run_matches.json', 'r') as f:
    mapping = json.load(f)

with open('non_invasive_fusion/checkpoints_shared_head.py', 'r') as f:
    content = f.read()

def replace_model_dir(match):
    full_match = match.group(0)
    run_id = match.group(1)
    
    if run_id in mapping:
        model_dir = mapping[run_id]
        # Replace the empty model_dir with the new path
        new_match = re.sub(r'"model_dir":\s*""', f'"model_dir": "{model_dir}"', full_match)
        return new_match
    return full_match

# Regex looks for lines containing run_link with a wandb run ID, followed by an empty model_dir.
pattern = r'\{\s*"run_link":\s*"[^"]*/runs/([^"?]+)(?:\?[^"]*)?",\s*"model_dir":\s*""\s*\}'
new_content = re.sub(pattern, replace_model_dir, content)

with open('non_invasive_fusion/checkpoints_shared_head.py', 'w') as f:
    f.write(new_content)

print("Updated checkpoints_shared_head.py")