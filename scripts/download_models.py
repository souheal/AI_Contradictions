"""
تحميل النماذج مع resume تلقائي عند انقطاع الاتصال
شغّل هذا أولاً قبل التدريب
"""
import os
import time

# استخدام mirror بديل
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'

from huggingface_hub import snapshot_download

MODELS_CACHE = r"C:\Users\Owner\Desktop\ConsistencyAi\models\cache"
os.makedirs(MODELS_CACHE, exist_ok=True)

models_to_download = [
    ("intfloat/multilingual-e5-base", "sts_base"),
]

for model_id, local_name in models_to_download:
    local_path = os.path.join(MODELS_CACHE, local_name)
    if os.path.exists(local_path) and os.listdir(local_path):
        print(f"✅ {model_id} موجود مسبقاً في: {local_path}")
        continue

    print(f"\nتحميل: {model_id}")
    print(f"الوجهة: {local_path}")

    max_retries = 10
    for attempt in range(1, max_retries + 1):
        try:
            snapshot_download(
                repo_id=model_id,
                local_dir=local_path,
                resume_download=True,       # يكمل من حيث توقف
                ignore_patterns=["*.msgpack", "flax_model*", "tf_model*", "rust_model*"]
            )
            print(f"✅ تم تحميل {model_id}")
            break
        except Exception as e:
            print(f"  [محاولة {attempt}/{max_retries}] فشل: {str(e)[:80]}")
            if attempt < max_retries:
                wait = 10 * attempt
                print(f"  انتظار {wait} ثانية ثم إعادة المحاولة...")
                time.sleep(wait)
            else:
                print(f"  ⚠️ فشل تحميل {model_id} بعد {max_retries} محاولات")

print("\n" + "=" * 50)
print("النماذج المحملة:")
for _, name in models_to_download:
    path = os.path.join(MODELS_CACHE, name)
    if os.path.exists(path):
        files = os.listdir(path)
        size = sum(os.path.getsize(os.path.join(path, f))
                   for f in files if os.path.isfile(os.path.join(path, f)))
        print(f"  {name}: {size/1024**3:.2f} GB ({len(files)} ملف)")
    else:
        print(f"  {name}: ❌ غير موجود")
