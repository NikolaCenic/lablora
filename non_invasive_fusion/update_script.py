import json
import re

with open('checkpoints_shared_head.py', 'r') as f:
    content = f.read()

with open('run_matches.json', 'r') as f:
    matches = json.load(f)

def repl(match):
    full_match = match.group(0)
    run_link = match.group(1)
    run_id_search = re.search(r'/runs/([a-zA-Z0-9]+)', run_link)
    if run_id_search:
        run_id = run_id_search.group(1)
        if run_id in matches:
            return f'"run_link": "{run_link}", "model_dir": "{matches[run_id]}"'
        else:
            print(f"run_id {run_id} not found in matches")
    return full_match

new_content = re.sub(r'"run_link":\s*"(https://[^"]+)",\s*"model_dir":\s*""', repl, content)

with open('checkpoints_shared_head.py', 'w') as f:
    f.write(new_content)

print("Done")
