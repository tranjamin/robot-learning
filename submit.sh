#!/bin/sh

TEAM_NAME="Our-Team-Name"
GROUP="G04"
MEMBERS='\"Benjamin Tran\" \"Nikola Jakimov\" \"Aleksandr Manzhin\"'
HIGHPOLICY=high.onnx
LOWPOLICY=low.onnx

make export HIGH=$HIGHPOLICY LOW=$LOWPOLICY GROUP="$GROUP" TEAM="$TEAM_NAME" MEMBERS="$MEMBERS"
make check SUB=submission # the referee’s own check; prints your receipt (two SHA-256)
make package 