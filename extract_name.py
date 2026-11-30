import os
# Set the directory path
# python extract_name.py
# =================================
# directory_path = "./data/LSUI/train/input"
# output_file_path = "./data/LSUI/train/traindata_list.txt"

# directory_path = "./data/UFO/val/input"
# output_file_path = "./data/UFO/val/valdata_list.txt"

# directory_path = "./data/UFO/train/input"
# output_file_path = "./data/UFO/train/traindata_list.txt"

# ===============
# directory_path = "./data/uieb/valid/input"
# output_file_path = "./data/uieb/valid/validdata_list.txt"
# directory_path = "./data/uieb/train/input"
# output_file_path = "./data/uieb/train/traindata_list.txt"

directory_path = "./data/uieb/train/input"
output_file_path = "./data/uieb/train/data_list.txt"
# ===============



# Set the path for the output text file
# List all files in the directory
all_files = os.listdir(directory_path)

# Filter out directories, keep only files
file_names = [f for f in all_files if os.path.isfile(os.path.join(directory_path, f))]

# Write the file names to a text file
with open(output_file_path, 'w') as file:
    for name in file_names:
        file.write(name + '\n')

print(f"File names saved to {output_file_path}")