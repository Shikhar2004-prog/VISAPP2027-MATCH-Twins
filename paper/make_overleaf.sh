#!/bin/bash
# self-contained Overleaf/submission zip (anonymous): sources, figures, tables, style files, bibliography
cd /storage/shikhar/visapp_pos/paper
rm -rf /tmp/vp_overleaf && mkdir -p /tmp/vp_overleaf/VISAPP2027_MatchedTwins
cp main.tex abstract.tex sec_*.tex fig_arch.tex numbers.tex numbers_auto.tex refs.bib main.bbl SCITEPRESS.sty SCITEPRESS.eps apalike.sty apalike.bst article.cls /tmp/vp_overleaf/VISAPP2027_MatchedTwins/
cp -r figs tables /tmp/vp_overleaf/VISAPP2027_MatchedTwins/
(cd /tmp/vp_overleaf && rm -f VISAPP2027_MatchedTwins_overleaf.zip && zip -qr VISAPP2027_MatchedTwins_overleaf.zip VISAPP2027_MatchedTwins)
mkdir -p ../submission && cp /tmp/vp_overleaf/VISAPP2027_MatchedTwins_overleaf.zip ../submission/ && cp main.pdf ../submission/VISAPP2027_MatchedTwins_anonymous.pdf
echo "overleaf zip -> submission/VISAPP2027_MatchedTwins_overleaf.zip"
