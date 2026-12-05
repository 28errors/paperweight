#!/usr/bin/env bash
# Sweep temperature for grounded mode. Grounded continuations want a LOW temperature
# because the passage already supplies the content; high temperature makes the model
# drift away from what it was given.
set -uo pipefail
cd /mnt/c/Users/onfoe/paperweight || exit 1
W="$(pwd)/out/weights_v4_scratch.js"

for T in 0.35 0.5 0.7; do
  echo "=== T=$T"
  for q in "alice fell down the rabbit hole" \
           "the queen shouted off with her head" \
           "a white rabbit with pink eyes"; do
    OUT=$(node -e '
const fs=require("fs"),path=require("path");
const PPW=require("./out/kernel.js"),RET=require("./out/retrieval.js"),ASK=require("./out/grounded.js");
const w=process.argv[1], q=process.argv[2], T=parseFloat(process.argv[3]);
const m=fs.readFileSync(w,"utf8").match(/PPW_B64\s*=\s*.([A-Za-z0-9+/=]+)./);
const idx=JSON.parse(fs.readFileSync("data/index/index.json","utf8"));
const e=PPW.buildEngine(m[1]), r=RET.build(idx), a=ASK.build(e,r,{maxNew:45,temperature:T});
const res=a.ask(q);
console.log(JSON.stringify(res.answered ? res.answer : "[abstained]"));
' "$W" "$q" "$T")
    printf "  %-38s %s\n" "$q" "$OUT"
  done
  echo
done
