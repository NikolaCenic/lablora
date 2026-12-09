import re

with open('/home/nikolac/non-invasive-stenosis-cls/non_invasive_fusion/checkpoints_shared_head.py', 'r') as f:
    content = f.read()

# First find all valid mappings of run_id -> model_dir
valid_mappings = {}
# Match lines with run_link and a non-empty model_dir
pattern = r'\{\s*"run_link"\s*:\s*"[^"]*/runs/([^"?]+)(?:\?[^"]*)?",\s*"model_dir"\s*:\s*"([^"]+)"\s*\}'
for match in re.finditer(pattern, content):
    run_id, model_dir = match.groups()
    valid_mappings[run_id] = model_dir

def replace_model_dir(match):
    full_match = match.group(0)
    run_id = match.group(1)
    
    if run_id in valid_mappings:
        model_dir = valid_mappings[run_id]
        new_match = re.sub(r'"model_dir":\s*""', f'"model_dir": "{model_dir}"', full_match)
        return new_match
    return full_match

# Now replace empty ones that are known
empty_pattern = r'\{\s*"run_link"\s*:\s*"[^"]*/runs/([^"?]+)(?:\?[^"]*)?",\s*"model_dir"\s*:\s*""\s*\}'
new_content = re.sub(empty_pattern, replace_model_dir, content)

with open('/home/nikolac/non-invasive-stenosis-cls/non_invasive_fusion/checkpoints_shared_head.py', 'w') as f:
    f.write(new_content)

print("Updated missing model_dirs based on existing valid entries in the file.")
