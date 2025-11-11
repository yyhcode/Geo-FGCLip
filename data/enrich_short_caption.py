#!/usr/bin/env python3
"""
Enrich FGCLIP dataset with short captions by calling LLM API.

直接修改下面的变量即可使用。
"""

import json
import os
import time
from tqdm import tqdm
from openai import OpenAI
from threading import Thread, Lock
from queue import Queue

# ==================== 配置变量 ====================
# 输入文件路径
INPUT_FILE = "/media/data5/zhangquan/yyh/data/GeoText1652_Dataset/train_fgclip_format.json"

# 输出文件路径
OUTPUT_FILE = "/media/data5/zhangquan/yyh/data/GeoText1652_Dataset/train_fgclip_format_enriched.json"

# API配置 - 多key配置
API_KEYS = [
    "sk-74e49f7a7d1141d9802ef19afb46db4a",  # API Key 1
    "sk-87ed37b75f0147b9ae400a6f0251851a",  # API Key 2
    "sk-c9dc1a8ab9684584acea2ff18a12f030",  # API Key 3
    "sk-44ace370473e45fd8552fa8fe54ac9ad",  # API Key 4
    "sk-9b81402280d5422baedd045daa2bf52a",  # API Key 5
    "sk-a9a15cea642148329c7582a794a65c18",  # API Key 6
    "sk-3b4753d7e2c846e6bdac0e2df7a817e3",  # API Key 7
    "sk-d2b6745bed9a4412a0d19fd83e7ca01b",  # API Key 8
]
BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"

# 并发worker数量（应该等于API_KEYS的数量）
NUM_WORKERS = len(API_KEYS)

# 批处理大小（每处理多少条保存一次，用于断点续传）
BATCH_SIZE = 240

# 是否断点续传（True: 跳过已有short_caption的条目，False: 重新处理所有条目）
RESUME = True

# API调用延迟（秒），避免速率限制
API_DELAY = 0.1

# 最大重试次数
MAX_RETRIES = 3

# 测试模式：限制处理的条目数量（设为None表示处理所有条目，设为数字表示只处理前N条）
TEST_LIMIT = None  # 设为None表示处理所有条目，设为数字表示只处理前N条（用于测试）
# ================================================


def load_json(file_path):
    """Load JSON file."""
    print(f"Loading data from: {file_path}")
    with open(file_path, 'r', encoding='utf-8') as f:
        try:
            data = json.load(f)
        except json.JSONDecodeError as e:
            print(f"\n[Warn] JSON decode failed: {e}")
            raise
    print(f"Loaded {len(data)} entries")
    return data


def save_json(data, file_path):
    """Save JSON file."""
    print(f"\nSaving to: {file_path}")
    os.makedirs(os.path.dirname(file_path) if os.path.dirname(file_path) else '.', exist_ok=True)
    tmp_path = file_path + ".tmp"
    with open(tmp_path, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
        f.flush()
        os.fsync(f.fileno())
    # Atomic replace to avoid partial writes
    os.replace(tmp_path, file_path)
    print("Saved!")


def generate_short_caption(client, caption, max_retries=3):
    """
    Generate short caption using LLM API.
    
    Args:
        client: OpenAI client instance
        caption: Long caption to condense
        max_retries: Maximum number of retry attempts
    
    Returns:
        Generated short caption or empty string on failure
    """
    if not caption or not caption.strip():
        return ""
    
    prompt = f"{caption}\nThis is an image description. Please condense it to within 30 words."
    
    for attempt in range(max_retries):
        try:
            completion = client.chat.completions.create(
                model="qwen-plus",
                messages=[
                    {"role": "system", "content": "You are a helpful assistant."},
                    {"role": "user", "content": prompt},
                ],
            )
            
            # Extract the response text
            short_caption = completion.choices[0].message.content.strip()
            return short_caption
            
        except Exception as e:
            if attempt < max_retries - 1:
                wait_time = (attempt + 1) * 2  # Exponential backoff: 2s, 4s, 6s
                print(f"\nError on attempt {attempt + 1}: {e}. Retrying in {wait_time}s...")
                time.sleep(wait_time)
            else:
                print(f"\nFailed after {max_retries} attempts: {e}")
                return ""
    
    return ""


def worker_thread(worker_id, api_key, task_queue, data, result_lock, save_lock, stats, output_file, batch_size, api_delay, max_retries):
    """
    Worker thread function for parallel processing.
    
    Args:
        worker_id: Worker thread ID
        api_key: API key for this worker
        task_queue: Queue of indices to process
        data: Data list (shared)
        result_lock: Lock for thread-safe updates
        stats: Shared statistics dict
        output_file: Output file path
        batch_size: Batch size for saving
        api_delay: Delay between API calls
        max_retries: Maximum retry attempts
    """
    client = OpenAI(
        api_key=api_key,
        base_url=BASE_URL,
    )
    
    local_enriched = 0
    local_skipped = 0
    local_failed = 0
    
    while True:
        try:
            # Get task from queue (blocking with timeout)
            try:
                idx = task_queue.get(timeout=1)
            except:
                break  # Queue is empty, worker done
            
            item = data[idx]
            caption = item.get("caption", "")
            
            # Skip if short_caption already exists
            if item.get("short_caption", "").strip():
                local_skipped += 1
                task_queue.task_done()
                continue
            
            # Generate short caption
            short_caption = generate_short_caption(client, caption, max_retries)
            
            # Thread-safe update
            with result_lock:
                if short_caption:
                    item["short_caption"] = short_caption
                    local_enriched += 1
                    stats["enriched"] += 1
                else:
                    local_failed += 1
                    stats["failed"] += 1
                
                stats["processed"] += 1
                needs_save = (stats["processed"] % batch_size == 0)
            
            task_queue.task_done()
            
            # Save outside result lock but with save_lock to avoid concurrent writes
            if needs_save and output_file:
                with save_lock:
                    save_json(data, output_file)
            
            time.sleep(api_delay)
            
        except Exception as e:
            print(f"\n[Worker {worker_id}] Error: {e}")
            task_queue.task_done()
            local_failed += 1
    
    # Update final stats for skipped entries
    with result_lock:
        stats["skipped"] += local_skipped
    
    print(f"[Worker {worker_id}] Finished. Local stats: Enriched={local_enriched}, Skipped={local_skipped}, Failed={local_failed}")


def enrich_short_captions_parallel(data, api_keys, batch_size=100, resume_index=0, output_file=None, api_delay=0.1, max_retries=3, test_limit=None, num_workers=None):
    """
    Enrich dataset with short captions using parallel workers.
    
    Args:
        data: List of data entries
        api_keys: List of API keys
        batch_size: Number of entries to process before saving
        resume_index: Index to resume from
        output_file: Output file path for intermediate saves
        api_delay: Delay between API calls (seconds)
        max_retries: Maximum retry attempts for API calls
        test_limit: Limit number of entries to process (None for all)
        num_workers: Number of worker threads (default: len(api_keys))
    
    Returns:
        Updated data list
    """
    if num_workers is None:
        num_workers = len(api_keys)
    
    total = len(data)
    
    # Apply test limit if specified
    if test_limit is not None:
        total = min(total, resume_index + test_limit)
        print(f"TEST MODE: Processing only {test_limit} entries (from index {resume_index} to {total})")
    
    print(f"\nProcessing {total} entries with {num_workers} workers (resuming from index {resume_index})...")
    print(f"Entries with existing short_caption: {sum(1 for item in data[:resume_index] if item.get('short_caption', '').strip())}")
    
    # Collect tasks (indices that need processing)
    task_queue = Queue()
    for i in range(resume_index, total):
        item = data[i]
        # Only add to queue if short_caption is empty
        if not item.get("short_caption", "").strip():
            task_queue.put(i)
    
    total_tasks = task_queue.qsize()
    print(f"Total tasks to process: {total_tasks}")
    
    # Shared locks and statistics
    result_lock = Lock()
    save_lock = Lock()
    stats = {
        "processed": 0,
        "enriched": 0,
        "skipped": 0,
        "failed": 0,
    }
    
    # Create and start worker threads
    workers = []
    for i in range(num_workers):
        api_key = api_keys[i % len(api_keys)]  # Round-robin API key assignment
        worker = Thread(
            target=worker_thread,
            args=(i, api_key, task_queue, data, result_lock, save_lock, stats, output_file, batch_size, api_delay, max_retries),
            daemon=True
        )
        worker.start()
        workers.append(worker)
        print(f"Started worker {i} with API key {api_key[:10]}...")
    
    # Progress monitoring
    last_save_count = 0
    try:
        while task_queue.qsize() > 0 or any(w.is_alive() for w in workers):
            time.sleep(5)  # Check every 5 seconds
            processed = stats["processed"]
            enriched = stats["enriched"]
            skipped = stats["skipped"]
            failed = stats["failed"]
            
            # Show progress
            remaining = task_queue.qsize()
            progress = total_tasks - remaining
            print(f"\r[Progress] Processed: {processed}/{total_tasks} | Enriched: {enriched} | Skipped: {skipped} | Failed: {failed} | Remaining: {remaining}", end="", flush=True)
            
            # Auto-save if needed (beyond batch_size)
            if processed - last_save_count >= batch_size and output_file:
                with save_lock:
                    save_json(data, output_file)
                    last_save_count = processed
                    print(f"\n[Auto-save] Saved progress at {processed} entries")
    except KeyboardInterrupt:
        print("\n\n⚠️  Interrupted by user. Saving progress...")
        with result_lock:
            save_json(data, output_file)
    
    # Wait for all workers to finish
    print("\nWaiting for workers to finish...")
    for worker in workers:
        worker.join()
    
    print(f"\n\nFinal Statistics:")
    print(f"  Total entries: {total}")
    print(f"  Processed: {stats['processed']}")
    print(f"  Enriched: {stats['enriched']}")
    print(f"  Skipped: {stats['skipped']}")
    print(f"  Failed: {stats['failed']}")
    
    return data


def main():
    # 检查API Keys
    if not API_KEYS or len(API_KEYS) == 0:
        raise ValueError("API keys not provided. Please add API keys to API_KEYS list in the script")
    
    if NUM_WORKERS == 0:
        raise ValueError("NUM_WORKERS must be > 0")
    
    print(f"\n{'='*60}")
    print(f"配置信息:")
    print(f"  API Keys数量: {len(API_KEYS)}")
    print(f"  Worker线程数: {NUM_WORKERS}")
    print(f"  批处理大小: {BATCH_SIZE}")
    print(f"  API延迟: {API_DELAY}秒")
    if TEST_LIMIT is not None:
        print(f"  ⚠️  TEST MODE: 只处理前 {TEST_LIMIT} 条")
    print(f"{'='*60}\n")
    
    # Load data
    if RESUME and os.path.exists(OUTPUT_FILE):
        print(f"从现有文件恢复: {OUTPUT_FILE}")
        try:
            data = load_json(OUTPUT_FILE)
            # Count how many already have short_caption
            existing_count = sum(1 for item in data if item.get('short_caption', '').strip())
            resume_index = existing_count
            print(f"发现 {existing_count} 条已有 short_caption 的条目。从此处继续...")
        except Exception:
            print("[Warn] 恢复文件损坏或不完整，将从输入文件重新开始（不恢复）")
            data = load_json(INPUT_FILE)
            resume_index = 0
    else:
        data = load_json(INPUT_FILE)
        resume_index = 0
    
    # Enrich short captions using parallel workers
    enrich_short_captions_parallel(
        data, 
        API_KEYS, 
        BATCH_SIZE, 
        resume_index, 
        OUTPUT_FILE, 
        API_DELAY, 
        MAX_RETRIES, 
        TEST_LIMIT,
        NUM_WORKERS
    )
    
    # Final save
    save_json(data, OUTPUT_FILE)
    
    # Print sample
    print("\n" + "="*50)
    print("示例结果:")
    for item in data:
        if item.get('short_caption', '').strip():
            print(json.dumps({
                'f_path': item.get('f_path'),
                'caption': item.get('caption', '')[:100] + '...',
                'short_caption': item.get('short_caption'),
            }, indent=2, ensure_ascii=False))
            break


if __name__ == "__main__":
    main()

