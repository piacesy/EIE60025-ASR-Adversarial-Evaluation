"""Shard HMM decoding by source after creating the shared clean cache once."""
import argparse
import multisource_aro as study

p=argparse.ArgumentParser()
p.add_argument('--model',choices=['A01','A02'],required=True)
p.add_argument('--sources',nargs='*',default=[])
a=p.parse_args()
assert set(a.sources)<=set(study.SOURCES)
study.SOURCES=a.sources
study.transfer(argparse.Namespace(model=a.model,device='cpu'))
