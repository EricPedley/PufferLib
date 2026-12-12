#!/bin/bash
# Upload what a cloud job needs to s3://$BUCKET/pl5/ (a public-read bucket: the instance fetches
# with curl, no credentials; the uploader's own bandwidth is the slow part, so upload once):
# the repo at HEAD (without resources/), the working tree's tailsitter.dat and generated headers,
# raylib, the job scripts, and any extra files (courses, an initial policy) given as arguments.
#   BUCKET=my-bucket ts_cloud/bundle.sh [ocean/tailsitter/courses/train300.dat ts_distill5/init.bin ...]
set -e
cd "$(dirname "$0")/.."
: "${BUCKET:?set BUCKET}"
T=$(mktemp -d)
git archive --format=tar --prefix=PufferLib5/ HEAD -- . ':(exclude)resources' > $T/src.tar
tar --transform 's,^,PufferLib5/,' -rf $T/src.tar ocean/tailsitter/tailsitter.dat ocean/tailsitter/tailsitter_gpu.cuh \
    ocean/tailsitter/ts_wp_gpu.cuh raylib-5.5_linux_amd64
gzip -f $T/src.tar
aws s3 cp $T/src.tar.gz s3://$BUCKET/pl5/src.tar.gz --only-show-errors
for f in ts_cloud/job_train.sh ts_cloud/job_sweep.sh "$@"; do aws s3 cp "$f" s3://$BUCKET/pl5/$(basename "$f") --only-show-errors; done
rm -rf $T
echo "uploaded to https://$BUCKET.s3.$(aws configure get region).amazonaws.com/pl5/"
