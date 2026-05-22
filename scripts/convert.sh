set -x
cd "${WORKSPACE:-"$(dirname "$0")/.."}"
export PYTHON_BIN=${PYTHON_BIN:-"../miniconda3/envs/vrl/bin/python"}

# 函数：检查目录中是否有safetensors或bin文件
check_model_files() {
    local dir="$1"
    if [ -d "$dir" ] && find "$dir" \( -name "*.safetensors" -o -name "*.bin" \) -print -quit | grep -q .; then
        return 0 # 存在模型文件
    else
        return 1 # 不存在模型文件
    fi
}

# 检查是否是目录
if [ -d "$1" ]; then
    # 检查是否有模型文件
    if check_model_files "$1"; then
        echo "找到模型文件（safetensors或bin），正常执行..."
    else
        echo "未找到模型文件，执行convert.sh..."

        # 获取最后一个文件夹名
        folder_name=$(basename "$1")

        if [ "$folder_name" = "huggingface" ]; then
            # 如果最后一个文件夹是huggingface，使用上层目录作为local_dir
            convert_path=$(dirname "$1")
            echo "检测到huggingface文件夹，使用上层目录进行转换: $convert_path"
            if [ -d "$convert_path" ]; then
                ${PYTHON_BIN} -m verl.model_merger merge --backend=fsdp --local_dir="$convert_path" --target_dir="$1"
            else
                echo "错误：上层目录 $convert_path 不存在"
                exit 1
            fi
        else
            # 如果不是huggingface文件夹，直接转换当前目录
            echo "直接转换当前目录: $1"
            ${PYTHON_BIN} -m verl.model_merger merge --backend=fsdp --local_dir="$1" --target_dir="$1"
        fi

        # 检查转换后是否有模型文件
        if check_model_files "$1"; then
            echo "转换成功，找到模型文件"
        else
            echo "警告：转换后仍未找到模型文件"
            exit 1
        fi
    fi
fi
