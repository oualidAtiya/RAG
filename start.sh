unzip datasets_public
unzip datasets_private
unzip vllm-0.10.1.zip
mkdir data/raw -p
mv vllm-0.10.1 ./data/raw
mv private ./datasets_public
make run