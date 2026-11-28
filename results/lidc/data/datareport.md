# LIDC data report (Step 2)

```
patients downloaded per split: {'train': 699, 'test': 149, 'val': 148} | pending (clustering failed): 9
nodules (all clusters cropped) per split: {'train': 1895, 'test': 371, 'val': 340}
included nodules per split: {'train': 1022, 'test': 178, 'val': 164}

labelled (included, mean malignancy != 3):
split       train  val  test
malignancy                  
benign        487   76    95
malignant     383   60    66

grouping rule (train+val counts): 
  subtlety: value 1 (train 10, val 0) -> 2
  subtlety: value 2 (train 47, val 6) -> 3
  sphericity: value 2 (train 24, val 2) -> 3
  margin: value 1 (train 17, val 2) -> 2
  margin: value 2 (train 62, val 6) -> 3
  lobulation: value 5 (train 14, val 4) -> 4
  lobulation: value 4 (train 59, val 9) -> 3
  spiculation: value 5 (train 23, val 3) -> 4
  spiculation: value 4 (train 60, val 7) -> 3
  texture: value 2 (train 17, val 0) -> 1
  texture: value 3 (train 22, val 2) -> 4
  texture: value 1 (train 52, val 8) -> 4

per-concept counts after grouping (value: train / val / test; * = < 10 in train or val):
  subtlety: 3: 203/34/36, 4: 280/42/58, 5: 387/60/67
  calcification: 0: 736/123/137, 1: 134/13/24
  sphericity: 3: 252/37/54, 4: 393/58/60, 5: 225/41/47
  margin: 3: 152/25/40, 4: 304/52/44, 5: 414/59/77
  lobulation: 1: 454/83/86, 2: 244/30/40, 3: 172/23/35
  spiculation: 1: 539/91/93, 2: 213/28/38, 3: 118/17/30
  texture: 4: 135/17/35, 5: 735/119/126

concept vs malignancy (train): Spearman rho, and malignant fraction per grouped value
  subtlety     rho +0.438 | {3: 0.16, 4: 0.32, 5: 0.68}
  calcification rho -0.353 | {0: 0.51, 1: 0.03}
  sphericity   rho -0.081 | {3: 0.47, 4: 0.47, 5: 0.36}
  margin       rho -0.284 | {3: 0.66, 4: 0.51, 5: 0.3}
  lobulation   rho +0.521 | {1: 0.2, 2: 0.62, 3: 0.82}
  spiculation  rho +0.547 | {1: 0.23, 2: 0.74, 3: 0.87}
  texture      rho -0.164 | {4: 0.63, 5: 0.41}

TRUE concepts -> malignancy, logistic regression (train -> val): balanced accuracy 0.821 (concepts used: ['subtlety', 'calcification', 'sphericity', 'margin', 'lobulation', 'spiculation', 'texture'])

inter-radiologist agreement (train+val included nodules, n=1186):
      concept  mean_pairwise_exact  kripp_alpha alpha_metric
     subtlety                0.409        0.372     interval
   sphericity                0.358        0.252     interval
       margin                0.407        0.369     interval
   lobulation                0.461        0.336     interval
  spiculation                0.544        0.397     interval
      texture                0.699        0.569     interval
calcification                0.928        0.680      nominal
   malignancy                0.378        0.446     interval

scanner / slice thickness, benign vs malignant (train):
malignancy          benign  malignant
manufacturer                         
GE MEDICAL SYSTEMS     291        232
Philips                 42         39
SIEMENS                127         85
TOSHIBA                 27         27
malignancy  benign  malignant
thk                          
<=1             68         37
1-1.5          178        124
1.5-2           59         56
2-2.5          116        112
>2.5            66         54
slice flag (side slice = centre or > 1 mm from target): {'test': 0.025, 'train': 0.002, 'val': 0.0} | benign/malignant (train): {0: 0.004, 1: 0.0}

exact duplicates (MD5 of crops) across splits: 0 groups; within any split: 1 duplicate crops
cosine reference, within-train nearest neighbour: median 0.897, p99 0.942, n>=0.95 16, n>=0.98 2 of 1895
  val -> nearest train: median 0.897, p99 0.933, max 0.9392, n>=0.95 0, n>=0.98 0
  test -> nearest train: median 0.896, p99 0.933, max 0.9355, n>=0.95 0, n>=0.98 0
  test -> nearest val: median 0.881, p99 0.928, max 0.9367, n>=0.95 0, n>=0.98 0

free space log:
time,batch,free_gb,note
2026-11-23 03:38:52,0,47.09,start
2026-11-23 04:18:34,20,46.85,every 20 batches
2026-11-23 04:24:35,0,47.43,start
2026-11-23 05:02:23,20,47.50,every 20 batches
2026-11-23 05:41:55,40,47.15,every 20 batches
2026-11-23 06:14:25,60,46.79,every 20 batches
2026-11-23 06:52:00,80,46.68,every 20 batches
2026-11-23 07:23:45,100,46.31,every 20 batches
2026-11-23 07:27:38,103,46.28,end

10 largest top-level folders on C: (MB, sizes only):
38144 Program Files
18512 Program Files (x86)
326 AMD
312 Desktop
8 $SysReset
1 OneDriveTemp
1 AMDAcp_v6.0.3.122_id_1
1 $Recycle.Bin
NA Documents and Settings
0 PerfLogs

```
