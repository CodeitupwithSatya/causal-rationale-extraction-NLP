import json

def explore_json_structure(file_path):
    with open(file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    print(f"Total transcripts loaded: {len(data)}")
    
    if len(data) > 0:
        first_item = data[0]
        print("\n--- Top-Level Keys ---")
        print(list(first_item.keys()))
        
        print("\n--- Metadata Sample ---")
        for key, value in first_item.items():
            if isinstance(value, list):
                print(f"{key}: [Array of {len(value)} items]")
            elif isinstance(value, dict):
                print(f"{key}: {list(value.keys())}")
            else:
                print(f"{key}: {value}")

if __name__ == "__main__":
    explore_json_structure("data/final_transcripts.json")