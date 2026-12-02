starts=[dt.datetime.strptime(r["started_utc"][:19], "%Y-%m-%dT%H:%M:%S")+dt.timedelta(hours=8) for r in rows]
idle samples before the first row: [(53.89, 345.0), (53.89, 345.0), (53.78, 345.0), (53.5, 345.0), (53.38, 345.0), (53.37, 345.0)]
cublas-bf16               3 s  2  [53, 59]                                     58.5    1755  ['000', '001']  row clock 1035.0
cublas-fp16               3 s  3  [368, 105, 87]                              367.8     915  ['000', '001', '004']  row clock 975.0
dram-copy                 6 s  5  [150, 98, 221, 112, 91]                     221.2    1755  ['000', '001']  row clock 1755.0