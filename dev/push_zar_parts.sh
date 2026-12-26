#!/usr/bin/env bash
# Push remaining Multiview_full.zar parts (part-010 .. part-138) in ~900MB batches.
set -u
cd /mnt/sata/projects/pixal3d-mv || exit 1

total=139
batch=10

for ((s=10; s<total; s+=batch)); do
  e=$((s + batch - 1))
  (( e >= total )) && e=$((total - 1))
  files=()
  for ((i=s; i<=e; i++)); do
    f=$(printf "output/zar_parts/Multiview_full.zar.part-%03d" "$i")
    [[ -f "$f" ]] && files+=("$f")
  done
  if (( ${#files[@]} == 0 )); then continue; fi
  echo "=== $(date +%H:%M:%S) batch $s-$e (${#files[@]} files)"
  git add "${files[@]}" || { echo "add failed"; exit 1; }
  git commit -q -m "Add helmet multiview outputs as zarc archive (part $(printf '%03d' $s)-$(printf '%03d' $e))" || { echo "commit failed"; exit 1; }
  if ! git push -q origin HEAD; then
    echo "push failed for batch $s-$e"
    exit 1
  fi
  echo "=== pushed batch $s-$e at $(date +%H:%M:%S)"
done
echo "ALL_DONE $(date +%H:%M:%S)"
