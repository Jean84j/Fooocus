import os
import ssl
import sys

print('[System ARGV] ' + str(sys.argv))

root = os.path.dirname(os.path.abspath(__file__))
sys.path.append(root)
os.chdir(root)

os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
os.environ["PYTORCH_MPS_HIGH_WATERMARK_RATIO"] = "0.0"
if "GRADIO_SERVER_PORT" not in os.environ:
    os.environ["GRADIO_SERVER_PORT"] = "7865"

ssl._create_default_https_context = ssl._create_unverified_context

import platform
import fooocus_version

from build_launcher import build_launcher
from modules.launch_util import is_installed, run, python, run_pip, requirements_met, delete_folder_content
from modules.model_loader import load_file_from_url

REINSTALL_ALL = False
TRY_INSTALL_XFORMERS = False


def prepare_environment():
    torch_index_url = os.environ.get('TORCH_INDEX_URL', "https://download.pytorch.org/whl/cu121")
    torch_command = os.environ.get('TORCH_COMMAND',
                                   f"pip install torch==2.1.0 torchvision==0.16.0 --extra-index-url {torch_index_url}")
    requirements_file = os.environ.get('REQS_FILE', "requirements_versions.txt")

    print(f"Python {sys.version}")
    print(f"Fooocus version: {fooocus_version.version}")

    if REINSTALL_ALL or not is_installed("torch") or not is_installed("torchvision"):
        run(f'"{python}" -m {torch_command}', "Installing torch and torchvision", "Couldn't install torch", live=True)

    if TRY_INSTALL_XFORMERS:
        if REINSTALL_ALL or not is_installed("xformers"):
            xformers_package = os.environ.get('XFORMERS_PACKAGE', 'xformers==0.0.23')
            if platform.system() == "Windows":
                if platform.python_version().startswith("3.10"):
                    run_pip(f"install -U -I --no-deps {xformers_package}", "xformers", live=True)
                else:
                    print("Installation of xformers is not supported in this version of Python.")
                    print(
                        "You can also check this and build manually: https://github.com/AUTOMATIC1111/stable-diffusion-webui/wiki/Xformers#building-xformers-on-windows-by-duckness")
                    if not is_installed("xformers"):
                        exit(0)
            elif platform.system() == "Linux":
                run_pip(f"install -U -I --no-deps {xformers_package}", "xformers")

    if REINSTALL_ALL or not requirements_met(requirements_file):
        run_pip(f"install -r \"{requirements_file}\"", "requirements")

    return


vae_approx_filenames = [
    ('xlvaeapp.pth', 'https://huggingface.co/lllyasviel/misc/resolve/main/xlvaeapp.pth'),
    ('vaeapp_sd15.pth', 'https://huggingface.co/lllyasviel/misc/resolve/main/vaeapp_sd15.pt'),
    ('xl-to-v1_interposer-v4.0.safetensors',
     'https://huggingface.co/mashb1t/misc/resolve/main/xl-to-v1_interposer-v4.0.safetensors')
]


def ini_args():
    from args_manager import args
    return args


prepare_environment()
build_launcher()
args = ini_args()

if args.gpu_device_id is not None:
    os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu_device_id)
    print("Set device to:", args.gpu_device_id)

if args.hf_mirror is not None:
    os.environ['HF_MIRROR'] = str(args.hf_mirror)
    print("Set hf_mirror to:", args.hf_mirror)

from modules import config
from modules.hash_cache import init_cache

os.environ["U2NET_HOME"] = config.path_inpaint
os.environ['GRADIO_TEMP_DIR'] = config.temp_path

if config.temp_path_cleanup_on_launch:
    print(f'[Cleanup] Attempting to delete content of temp dir {config.temp_path}')
    result = delete_folder_content(config.temp_path, '[Cleanup] ')
    if result:
        print("[Cleanup] Cleanup successful")
    else:
        print(f"[Cleanup] Failed to delete content of temp dir.")


# CUSTOM_MODEL_NAME = "SDXL_fabledIllusion_v8Periapsis.safetensors"
# CUSTOM_MODEL_GDRIVE_ID = "1wKn4OlODAlCeH2pitTg-rver-ZPfOp7c"

# CUSTOM_MODEL_NAME = "SDXL_worksRealPhoto_v04.safetensors"
# CUSTOM_MODEL_GDRIVE_ID = "1qTWs9JidcetT9VkF2odkNbwhyAexoDXg"

# CUSTOM_MODEL_NAME = "SDXL_tenstripXlpony_x7ftr.safetensors"
# CUSTOM_MODEL_GDRIVE_ID = "1KYn0E9ep3dtIsyfREBHCZVqSsMA62XRm"

# CUSTOM_MODEL_NAME = "gonzalomoXLFluxPony_v70PhotoXLDMD.safetensors"
# CUSTOM_MODEL_GDRIVE_ID = "1zRPtYybNzD2cxdXmWxA5DU5IRCgaU-SG"

# CUSTOM_MODEL_NAME = "ilustmix_v111.safetensors"
# CUSTOM_MODEL_GDRIVE_ID = "1gh5x1P6FQtQDY_kIjYEKoiLa8MzPoeFi"

CUSTOM_MODEL_NAME = "gonzalomo_MoP-Pro_v21.safetensors"
CUSTOM_MODEL_GDRIVE_ID = "1AN0U-79ElQ8DArJqheEPi_oRhGhOzW7H"



# Путь к файлу
CUSTOM_MODEL_PATH = os.path.join("./models/checkpoints", CUSTOM_MODEL_NAME)
# ======= 1. ЗАГРУЗКА КАСТОМНЫХ МОДЕЛЕЙ (ПЕРЕНЕСЕНО НАВЕРХ) =======
import subprocess

try:
    import gdown
except ImportError:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "gdown"])

custom_models = [
    # LoRA (раскомментируйте при необходимости)
   
    # ("1tLTbgKa24tDL-uImIxnPSLEn5SW2wIck", "./models/loras/XL_HyperdetailedColoredPencilV2SDXL.safetensors"),
    ("1G4YOV7CnO-XUi0-5peH3e58W0CQGTbl3", "./models/loras/XL_xl-innie.safetensors"),

    # Модель (раскомментировано и указан путь)
    (CUSTOM_MODEL_GDRIVE_ID, CUSTOM_MODEL_PATH),
]

for file_id, output_path in custom_models:
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    if not os.path.exists(output_path):
        print(f"Загружаем {output_path} ...")
        subprocess.run(["gdown", "--id", file_id, "-O", output_path])
    else:
        print(f"Файл уже существует: {output_path}")

# Устанавливаем вашу модель как базовую по умолчанию
config.default_base_model_name = CUSTOM_MODEL_NAME

# ======= 2. СКАЧИВАНИЕ ВСПОМОГАТЕЛЬНЫХ ФАЙЛОВ =======
def download_models(default_model, previous_default_models, checkpoint_downloads, embeddings_downloads, lora_downloads, vae_downloads):
    from modules.util import get_file_from_folder_list

    for file_name, url in vae_approx_filenames:
        load_file_from_url(url=url, model_dir=config.path_vae_approx, file_name=file_name)

    load_file_from_url(
        url='https://huggingface.co/lllyasviel/misc/resolve/main/fooocus_expansion.bin',
        model_dir=config.path_fooocus_expansion,
        file_name='pytorch_model.bin'
    )

    # Пропускаем скачивание стандартного чекпоинта, если наша модель уже на месте
    if args.disable_preset_download or os.path.exists(CUSTOM_MODEL_PATH):
        print('Пропущено скачивание стандартных моделей, используется кастомная.')
        return default_model, {}

    for file_name, url in checkpoint_downloads.items():
        model_dir = os.path.dirname(get_file_from_folder_list(file_name, config.paths_checkpoints))
        load_file_from_url(url=url, model_dir=model_dir, file_name=file_name)
    for file_name, url in embeddings_downloads.items():
        load_file_from_url(url=url, model_dir=config.path_embeddings, file_name=file_name)
    for file_name, url in lora_downloads.items():
        model_dir = os.path.dirname(get_file_from_folder_list(file_name, config.paths_loras))
        load_file_from_url(url=url, model_dir=model_dir, file_name=file_name)
    for file_name, url in vae_downloads.items():
        load_file_from_url(url=url, model_dir=config.path_vae, file_name=file_name)

    return default_model, checkpoint_downloads


config.default_base_model_name, config.checkpoint_downloads = download_models(
    config.default_base_model_name, config.previous_default_models, config.checkpoint_downloads,
    config.embeddings_downloads, config.lora_downloads, config.vae_downloads)

config.update_files()
init_cache(config.model_filenames, config.paths_checkpoints, config.lora_filenames, config.paths_loras)

from webui import *
