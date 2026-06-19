#!/bin/bash
set -e

BLOB_PATH="/home/heet18/.cache/huggingface/hub/models--sentence-transformers--all-MiniLM-L6-v2/blobs/53aa51172d142c89d9012cce15ae4d6cc0ca6895895114379cacb4fab128d9db"
SNAPSHOT_DIR="/home/heet18/.cache/huggingface/hub/models--sentence-transformers--all-MiniLM-L6-v2/snapshots/c9745ed1d9f207416be6d2e6f8de32d1f16199bf"
EXPECTED_SIZE=90868376

echo "Waiting for curl model weight download to complete..."
while true; do
    if [ -f "$BLOB_PATH" ]; then
        CURRENT_SIZE=$(stat -c%s "$BLOB_PATH" 2>/dev/null || echo 0)
        if [ "$CURRENT_SIZE" -eq "$EXPECTED_SIZE" ]; then
            echo "Download complete! Size is correct ($CURRENT_SIZE bytes)."
            break
        elif [ "$CURRENT_SIZE" -gt "$EXPECTED_SIZE" ]; then
            echo "Error: Downloaded file size ($CURRENT_SIZE) exceeds expected ($EXPECTED_SIZE). Re-downloading..."
            rm -f "$BLOB_PATH"
            curl -L https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/main/model.safetensors -o "$BLOB_PATH"
        else
            # Still downloading
            PERCENTAGE=$(echo "scale=2; $CURRENT_SIZE * 100 / $EXPECTED_SIZE" | bc)
            echo "Download progress: $PERCENTAGE% ($CURRENT_SIZE / $EXPECTED_SIZE bytes)..."
        fi
    else
        echo "Waiting for download to start..."
    fi
    sleep 15
done

# Create the symlink
echo "Creating model weights snapshot symlink..."
mkdir -p "$SNAPSHOT_DIR"
ln -sf ../../blobs/53aa51172d142c89d9012cce15ae4d6cc0ca6895895114379cacb4fab128d9db "$SNAPSHOT_DIR/model.safetensors"
echo "Symlink created successfully."

# Run the generator script
echo "Running Week 2 generator script..."
venv/bin/python scripts/generate_week2_outputs.py
echo "Week 2 pipeline execution complete."
