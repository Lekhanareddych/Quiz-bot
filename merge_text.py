import os

def merge_text_files(source_folder, output_file):
    # Open the output file in write mode
    with open(output_file, 'w', encoding='utf-8') as merged_file:
        # Loop through each file in the source folder
        for root, dirs, files in os.walk(source_folder):
            for file in files:
                # Only process .txt files
                if file.endswith('.txt'):
                    file_path = os.path.join(root, file)
                    with open(file_path, 'r', encoding='utf-8') as txt_file:
                        # Write the content of the file into the merged file
                        merged_file.write(txt_file.read() + "\n\n")  # Add a newline between files

    print(f"Merged document saved to: {output_file}")

# Specify the folder containing the chunk files
source_folder = "/Users/jhansik/Documents/NS/code_testing/Processed_Docs/lecture 24"  # Change this to your actual path
output_file = "MergedDocuments.txt"  # Specify the output merged file path

# Run the function
merge_text_files(source_folder, output_file)
