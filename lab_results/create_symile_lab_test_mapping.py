import pandas as pd
import json
def create_symile_lab_tests_mapping():
    labitems = pd.read_csv('/opt/data/symile-mimic/d_labitems.csv.gz')
    symile_data = pd.read_csv('/opt/data/symile-mimic/symile_mimic_data.csv')
    lab_tests_ids = [int(c) for c in symile_data.columns if c.startswith('5')]
    labitems = labitems[labitems['itemid'].isin(lab_tests_ids)]
    tests_labels = ['Troponin']
    tests_labels.extend(list(labitems['label'].unique()))
    tests_labels = sorted(tests_labels)
    outfile = 'symile_lab_test_mapping.json'
    with open(outfile, 'w') as f:
        json.dump({test:i for i, test in enumerate(tests_labels)}, f, indent=4, sort_keys=True)
    print(f'Mapping of SYMILE lab tests written to {outfile}!')
        
if __name__ == '__main__':
    create_symile_lab_tests_mapping()