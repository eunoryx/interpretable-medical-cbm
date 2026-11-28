"""All paths and hyperparameters for Study 1 (ResNet-18 classifier + SAE).

Every script reads from here, so a run is fully described by this file + the seed.
"""
import os
from pathlib import Path

# ---------------------------------------------------------------- paths
PROJECT_ROOT = Path(__file__).resolve().parent
# Data locations come from environment variables (see configs/paths.env.example); defaults are ./data/...
DATA_ROOT = Path(os.environ.get("DERM7PT_ROOT", PROJECT_ROOT / "data" / "derm7pt"))   # Derm7pt release_v0 folder
META_CSV = DATA_ROOT / "meta" / "meta.csv"
IMAGE_DIR = DATA_ROOT / "images"
# Official Derm7pt split. Values are 0-based row positions in meta.csv.
SPLIT_FILES = {
    "train": DATA_ROOT / "meta" / "train_indexes.csv",
    "val": DATA_ROOT / "meta" / "valid_indexes.csv",
    "test": DATA_ROOT / "meta" / "test_indexes.csv",
}

CKPT_DIR = PROJECT_ROOT / "checkpoints"
FEAT_DIR = PROJECT_ROOT / "features"
RESULTS_DIR = PROJECT_ROOT / "results"

SEED = 42

# ---------------------------------------------------------------- labels
# Standard 5-class grouping from Kawahara et al. (derm7pt reference code).
CLASSES = ["NEV", "MEL", "MISC", "SK", "BCC"]

DIAGNOSIS_TO_CLASS = {
    # NEV - nevi (7 raw labels)
    "blue nevus": "NEV",
    "clark nevus": "NEV",
    "combined nevus": "NEV",
    "congenital nevus": "NEV",
    "dermal nevus": "NEV",
    "recurrent nevus": "NEV",
    "reed or spitz nevus": "NEV",
    # MEL - melanoma (6 raw labels)
    "melanoma": "MEL",
    "melanoma (in situ)": "MEL",
    "melanoma (less than 0.76 mm)": "MEL",
    "melanoma (0.76 to 1.5 mm)": "MEL",
    "melanoma (more than 1.5 mm)": "MEL",
    "melanoma metastasis": "MEL",
    # MISC - everything else that is not SK/BCC (5 raw labels)
    "dermatofibroma": "MISC",
    "lentigo": "MISC",
    "melanosis": "MISC",
    "miscellaneous": "MISC",
    "vascular lesion": "MISC",
    # single-label classes
    "seborrheic keratosis": "SK",
    "basal cell carcinoma": "BCC",
}

# The 7-point checklist columns in meta.csv.
CHECKLIST = [
    "pigment_network",
    "streaks",
    "pigmentation",
    "regression_structures",
    "dots_and_globules",
    "blue_whitish_veil",
    "vascular_structures",
]
# Grouped (binary) version: present = any value other than "absent".
# blue_whitish_veil is already absent/present, so it is not duplicated here.
CHECKLIST_GROUPED = [c for c in CHECKLIST if c != "blue_whitish_veil"]
ABSENT_VALUE = "absent"

# ---------------------------------------------------------------- images
IMG_SIZE = 224
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# Images are 768x512 (aspect 1.5). Eval squashes the whole image to 224x224
# (no centre crop, so lesion borders are never cut). Train crops a region of
# similar aspect and squashes it the same way, so geometry matches eval.
AUG = dict(
    rrc_scale=(0.5, 1.0),
    rrc_ratio=(1.3, 1.7),
    hflip_p=0.5,
    vflip_p=0.5,          # dermoscopy has no canonical orientation
    rotation_deg=20,
    color_jitter=(0.1, 0.1, 0.1, 0.02),  # brightness, contrast, saturation, hue
)
AUG_STRONG = dict(
    rrc_scale=(0.3, 1.0),
    rrc_ratio=(1.2, 1.8),
    hflip_p=0.5,
    vflip_p=0.5,
    rotation_deg=45,
    color_jitter=(0.2, 0.2, 0.2, 0.05),
)
AUGS = {"light": AUG, "strong": AUG_STRONG}

# ---------------------------------------------------------------- classifier
# Defaults = the setting chosen on val (see results/classifier/chosen_checkpoint.json);
# classifier_best.pt is seed 0 of this setting.
CLF = dict(
    pretrained=True,
    epochs=12,
    batch_size=32,
    num_workers=4,
    lr=1e-4,
    weight_decay=1e-4,
    warmup_epochs=1,
    aug="strong",           # key into AUGS
    # Epoch selection: centred moving average of val balanced accuracy over
    # this many epochs; the centre epoch of the best window is kept.
    smooth_window=3,
    # "weighted_loss": class-weighted cross-entropy (inverse frequency)
    # "weighted_sampler": balanced sampling + plain cross-entropy
    imbalance="weighted_loss",
    label_smoothing=0.0,
    amp=True,
    ckpt_name="classifier_best.pt",   # the checkpoint every later step uses
)

# Tuning sweep (val only, one seed), then the chosen setting is rerun on fresh seeds.
CLF_TUNE = dict(
    tune_seed=42,
    grid=[  # overrides of CLF
        dict(lr=1e-4, epochs=12, aug="strong"),
        dict(lr=5e-5, epochs=12, aug="strong"),
        dict(lr=5e-5, epochs=15, aug="strong"),
        dict(lr=3e-5, epochs=15, aug="strong"),
        dict(lr=5e-5, epochs=15, aug="light"),
    ],
    final_seeds=[0, 1, 2],  # fresh seeds, not the one used for tuning
)

# ---------------------------------------------------------------- feature extraction
FEAT = dict(batch_size=64, num_workers=4)

# ---------------------------------------------------------------- SAE
SAE = dict(
    seed=SEED,
    d_in=512,
    d_hidden=4096,                  # default for a single run (--l1 / --d-hidden)
    d_hidden_sweep=[512, 1024, 4096],
    # Loss = MSE (mean over feature dims) + l1 * mean over images of sum_j a_j
    l1_sweep=[1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2],
    epochs=200,             # over the whole pool (~12.8k vectors with 30 views -> 50 steps/epoch)
    batch_size=256,
    lr=1e-3,
    # "global": centre with pool mean, then one scalar so mean ||x||^2 = d_in
    #           (keeps the relative scale of dims that the classifier's fc reads)
    # "zscore": per-dimension mean/std
    normalize="global",
    unit_norm_decoder=True, # stops L1 being dodged by shrinking acts / growing decoder
    resample_dead=True,
    resample_every=20,      # epochs
    resample_until=0.5,     # stop resampling after this fraction of training, so final numbers are settled
    log_print_every=50,

    # --- training pool (all unlabelled; test is never used) ---
    # Augmented views of Derm7pt TRAIN images through the frozen ResNet.
    # 0 = clean train features only. Uses the classifier's own training augmentation.
    aug_views=30,
    aug_name="strong",
    # Extra unlabelled dermoscopic images (e.g. HAM10000), same eval preprocessing as
    # Derm7pt (squash to 224x224, ImageNet norm), no augmentation, no labels/metadata read.
    extra_image_dir=os.environ.get("HAM10000_DIR"),   # None unless HAM10000_DIR is set; --extra-dir also works
    extra_exts=(".jpg", ".jpeg"),
    extra_exclude=("segmentation", "mask"),   # skip files whose path contains these (lesion masks)

    # lambda selection - val features only, no labels, decided before seeing results:
    # the sparsest setting (fewest avg active units on val) whose val FVU <= max_val_fvu.
    # FVU = fraction of variance unexplained = val SSE / val sum ||x||^2 in normalised space
    # (0 = perfect, 1 = no better than predicting the pool mean).
    max_val_fvu=0.20,
)

# ---------------------------------------------------------------- Study 2: concept bottleneck model
# One softmax head per checklist item, over the full set of values seen in TRAIN (fixed here so
# head sizes never depend on val/test). 3+3+4+4+3+2+8 = 27 concept probabilities.
CONCEPTS = {
    "pigment_network": ["absent", "atypical", "typical"],
    "streaks": ["absent", "irregular", "regular"],
    "pigmentation": ["absent", "diffuse irregular", "diffuse regular", "localized irregular"],
    "regression_structures": ["absent", "blue areas", "combinations", "white areas"],
    "dots_and_globules": ["absent", "irregular", "regular"],
    "blue_whitish_veil": ["absent", "present"],
    "vascular_structures": ["absent", "arborizing", "comma", "dotted", "hairpin", "linear irregular",
                            "within regression", "wreath"],
}
CBM = dict(
    # Backbone/optimiser/augmentation/epoch rule = the chosen Study 1 setting (CLF).
    train=dict(CLF, ckpt_name=None),
    seeds=[0, 1, 2],
    # Joint: loss = class-weighted CE(diagnosis) + lam * sum_k CE(concept head k)  (concept CE unweighted)
    lambda_sweep=[0.1, 1.0, 10.0],
    # The 27->5 diagnosis layer reads probabilities in [0, 1]; at the backbone lr (1e-4) its loss
    # stayed at chance for 12 epochs (runs kept in */cbm/old_dxlr1e-4/). Fixed, not tuned on val.
    dx_lr=1e-2,
    # Val score used for BOTH the epoch (centred 3-epoch moving average) and lambda (mean over seeds):
    #   score = 0.5 * (diagnosis balanced accuracy + mean over the 7 heads of concept balanced accuracy)
    # Independent: stage 1 = backbone + heads on concept loss only, epoch picked by the moving average
    # of mean concept balanced accuracy (no diagnosis signal). Stage 2 = diagnosis layer fitted on
    # ground-truth one-hot concepts of TRAIN (multinomial logistic regression, balanced class weights);
    # at val time it reads the stage-1 predicted concept probabilities.
    indep_C=1.0,             # inverse L2 strength of the stage-2 logistic regression
    indep_max_iter=5000,
)

# ---------------------------------------------------------------- CBM concept-head improvements (val only)
# Joint CBM, lambda 0.1, seeds 0/1/2. One change per variant; everything else = CBM above
# (same optimiser, epochs, augmentation, dx_lr, epoch rule = centred 3-epoch moving average of
# score = 0.5*(dx bal_acc + mean concept bal_acc)). No SAE / attribution on these yet.
#
# Merge rule (variant "merged"): these three heads become absent/present; every non-absent value -> present.
# The other 4 heads keep their full value sets.
CONCEPT_MERGE = {
    "pigmentation": {"absent": "absent", "diffuse irregular": "present", "diffuse regular": "present",
                     "localized irregular": "present"},
    "regression_structures": {"absent": "absent", "blue areas": "present", "combinations": "present",
                              "white areas": "present"},
    "vascular_structures": {"absent": "absent", "arborizing": "present", "comma": "present", "dotted": "present",
                            "hairpin": "present", "linear irregular": "present", "within regression": "present",
                            "wreath": "present"},
}
# Images are 768x512 (IMG_ASPECT 1.5). geometry="squash" = current pipeline (eval: whole image squashed
# to a square; train: RandomResizedCrop with ratio around 1.5, squashed). geometry="crop" = keep aspect:
# eval resizes the short side to img_size then centre-crops img_size x img_size (cuts ~1/6 of the width
# on each side); train uses the same RandomResizedCrop scale with the ratio range divided by 1.5
# (centred on 1), so train and eval geometry still match.
IMG_ASPECT = 1.5
CBM_IMPROVE = dict(
    lam=0.1,
    seeds=[0, 1, 2],
    variants={
        # (1) concept CE weighted per head, inverse train frequency counts.sum() / (K * counts)
        #     (same formula as the diagnosis weights; vascular "wreath" has 1 train case -> weight 51.6)
        "concept_weighted": dict(concept_weighted=True),
        # (1b) same weights, each capped at 10 after computing them (min(w, 10)); no renormalisation.
        #      With the current train counts only three weights exceed 10, all vascular:
        #      hairpin 12.9, linear irregular 10.3, wreath 51.6 -> 10. Every other weight is unchanged.
        "concept_weighted_cap10": dict(concept_weighted=True, concept_weight_cap=10.0),
        # (2) merged values, rule above
        "merged": dict(merge=True),
        # (3) as requested: 384, keep aspect, resize then centre-crop
        "res384_crop": dict(img_size=384, geometry="crop"),
        # controls for (3), added so the two parts of that change can be told apart:
        "res224_crop": dict(img_size=224, geometry="crop"),      # crop only
        "res384_squash": dict(img_size=384, geometry="squash"),  # resolution only
    },
    # "larger than seed noise": |mean_variant - mean_baseline| > 2 * sqrt(sd_v^2/3 + sd_b^2/3)
    # (sample sds over the 3 seeds). Also reported: whether the 3-seed ranges overlap.
    noise_k=2.0,
)

# ---------------------------------------------------------------- nevus vs melanoma (binary)
# A) post-hoc from the 5-class models: P(MEL) / (P(MEL) + P(NEV)), threshold 0.5, on NEV/MEL val cases.
# B) models trained on NEV/MEL cases only (official split), label 1 = MEL. Same settings as the chosen
#    Study 1 setting (CLF); class-weighted CE. Epoch = centre of the best 3-epoch moving average of val
#    balanced accuracy (diagnosis only, also for the CBM). CBM: joint, lambda fixed at the Study 2 choice
#    (not re-swept), diagnosis layer 27 -> 2 with the same dx_lr as Study 2.
NEVMEL = dict(
    classes=["NEV", "MEL"],
    seeds=[0, 1, 2],
    train=dict(CLF, ckpt_name=None),
    cbm_lambda=0.1,
    cbm_dx_lr=1e-2,
    threshold=0.5,
)

# ---------------------------------------------------------------- Study 2: concept-head attribution
# Heads are linear on the 512-d feature, and the SAE writes the feature as a sum of unit terms plus an
# error term, so each unit's contribution to a head's margin is exact (= gradient x activation = ablation).
# Margin for value v = logit_v - mean of the head's other logits. Top units are picked on TRAIN, scored on VAL.
ATTRIBUTION = dict(
    top_k=5,
    n_null=10000,            # random unit sets (matched on train firing rate) for the AUC null and ablation null
    fire_bins=10,            # firing-rate matching: quantile bins over units alive on train
    flag_fire_frac=0.5,      # top units firing on more than this fraction of train images are flagged
    alpha=0.05,              # Bonferroni over all cells tested, per test (AUC null; ablation null)
    main_heads=["blue_whitish_veil", "streaks", "pigment_network", "dots_and_globules"],
    weak_heads=["pigmentation", "regression_structures", "vascular_structures"],   # too weak to interpret
    # Study 1 has no concept heads: post-hoc linear probes on its frozen clean TRAIN features
    # (multinomial logistic regression, unweighted like the CBM heads' CE). A readout added afterwards.
    probe_C=1.0,
    probe_max_iter=5000,
    targets={   # name: (backbone, unit-analysis run folder, head source)
        "study1_probe": ("classifier", "ham10000", "probe"),
        "cbm_joint": ("cbm/joint_lam0.1_seed0", "cbm_joint_lam0.1_seed0", "cbm"),
        "cbm_independent": ("cbm/independent_seed0", "cbm_independent_seed0", "cbm"),
        "cbm_joint_seed1": ("cbm/joint_lam0.1_seed1", "cbm_joint_lam0.1_seed1", "cbm"),
        "cbm_independent_seed1": ("cbm/independent_seed1", "cbm_independent_seed1", "cbm"),
        "cbm_joint_seed2": ("cbm/joint_lam0.1_seed2", "cbm_joint_lam0.1_seed2", "cbm"),
        "cbm_independent_seed2": ("cbm/independent_seed2", "cbm_independent_seed2", "cbm"),
        # joint lambda 0.1 with class-weighted concept heads, weights capped at 10 (CBM_IMPROVE)
        **{f"cbm_jointcw10_seed{s}": (f"cbm/improve/concept_weighted_cap10/joint_lam0.1_seed{s}",
                                      f"cbm_improve_concept_weighted_cap10_joint_lam0.1_seed{s}", "cbm")
           for s in (0, 1, 2)},
    },
    # Bonferroni family = one seed's set of cells: Study 1 probes + joint + independent, 12 cells each
    # = 36 (fixed from the seed-0 run). Each seed is tested against the same threshold, 0.05/36.
    bonferroni_m=36,
)

# ---------------------------------------------------------------- unit analysis
ANALYSIS = dict(
    top_k_images=20,
    n_units_grid=50,
    # Grid ranking: mean activation over the train images where the unit fires (a > 0),
    # skipping units that fire on more than grid_max_fire_frac of train images.
    grid_max_fire_frac=0.5,
    min_positives=10,       # skip a label in a split if it has fewer positives (or negatives) than this
    holds_up_auc=0.70,      # a unit "holds up" if its train-best label has val AUC >= this
    # Shuffled-label control. Rows of the label matrix are permuted (one permutation for all
    # labels, so label co-occurrence is kept). Cheap, because activation ranks are fixed.
    n_shuffles=200,
    # Within-diagnosis check (within_dx.py): for units that hold up, AUC of the unit vs its label
    # inside one diagnosis class only. A (diagnosis, label, split) cell needs >= min_positives
    # positives AND negatives inside that diagnosis, otherwise it is skipped.
    within_dx_n_boot=2000,      # stratified bootstrap (pos and neg resampled separately) -> 95% percentile CI
    within_dx_n_perm=2000,      # label permutation inside the diagnosis -> null AUC distribution, one-sided p
    within_dx_n_strat_shuffles=200,  # whole search rerun with labels shuffled within diagnosis
    # AUC is one-directional: high activation -> label present. "absent" values are
    # their own one-vs-rest labels in the full set, so a unit that fires for absence still matches.
)

# ---------------------------------------------------------------- BiomedCLIP image backbone
# Approved 2026-11-19: download at the pinned revision, settings A/B/C, head lr 1e-3, squash geometry.
# Checkpoint: microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224 (Hugging Face, MIT licence,
# open_clip_pytorch_model.bin = 783,705,670 bytes; repo sha 9f341de24bfb00180f1b847274256e9b65a3a32e).
# Loading: hf_hub_download of open_clip_pytorch_model.bin + open_clip_config.json at that sha; the image
# tower is rebuilt as timm vit_base_patch16_224 (CLS-token pooling, 768-d) + the checkpoint's linear
# projection 768 -> 512, and only the "visual.*" weights are loaded (strict); the text tower is discarded.
# Heads sit on the 512-d projected embedding (same width as ResNet-18, so the CBM heads, the 27 -> 5
# diagnosis layer and the SAE settings carry over unchanged later).
# Input: same 224 squash geometry and "strong" augmentation as CLF; normalisation = BiomedCLIP's own
# mean/std below (not ImageNet's). Everything else = CLF: 12 epochs, 1 warmup epoch, cosine, AdamW
# wd 1e-4, class-weighted CE, AMP fp16, epoch = centre of the best 3-epoch moving average of val bal acc.
BIOMEDCLIP = dict(
    hf_repo="microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224",
    revision="9f341de24bfb00180f1b847274256e9b65a3a32e",
    feat_dim_trunk=768,
    feat_dim=512,
    mean=(0.48145466, 0.4578275, 0.40821073),
    std=(0.26862954, 0.26130258, 0.27577711),
    seeds=[0, 1, 2],
    batch_size=32,
    grad_checkpointing=False,     # switch on (same maths) only if batch 32 does not fit in 6 GB
    settings={
        # A: linear probe with augmentation: whole image tower (incl. projection) frozen, head only
        "frozen": dict(unfreeze_last_blocks=0, train_proj=False, backbone_lr=0.0, head_lr=1e-3),
        # B: last 4 of 12 transformer blocks + final LayerNorm + projection trained at a low lr
        "last4": dict(unfreeze_last_blocks=4, train_proj=True, backbone_lr=1e-5, head_lr=1e-3),
        # C: everything trained at a low lr
        "full": dict(unfreeze_last_blocks=12, train_proj=True, backbone_lr=1e-5, head_lr=1e-3),
    },
    # "larger than seed noise": same rule as CBM_IMPROVE (|delta| > 2 * sqrt(sd_a^2/3 + sd_b^2/3)),
    # plus whether the 3-seed ranges overlap. Reference = ResNet-18 (CLF, 5-class) and NEVMEL Part B.
    noise_k=2.0,
    # Switching rule (written before any BiomedCLIP run; val only):
    #   primary metrics = 5-class balanced accuracy and binary NEV/MEL balanced accuracy, mean over 3 seeds.
    #   "best setting" = ONE of A/B/C, the one with the highest average of the two primary metric means
    #   (a single backbone setting has to carry both tasks).
    #   Switch to BiomedCLIP only if that setting beats the ResNet-18 reference on BOTH metrics by more than
    #   the seed-noise rule above (delta > 0 and |delta| > noise_k * SE). Winning on only one metric ->
    #   keep ResNet-18 and report BiomedCLIP as an additional result.
    #   All three settings are reported; picking the best of 3 is itself a val selection, so the
    #   winner's val numbers are slightly optimistic.
    switch_metrics=("clf5_bal_acc", "nevmel_bal_acc"),
    reference=dict(clf5_bal_acc=0.580, nevmel_bal_acc=0.788),   # means; per-seed values read from results/
)


# ================================================================ BrEaST (second dataset)
# Approved 2026-11-23. Everything below was written BEFORE any BrEaST image was read or any model trained.
# Source: TCIA collection Breast-Lesions-USG v1 (doi 10.7937/9wkk-q141, CC BY 4.0), Pawlowska et al. 2024,
# Sci Data 11:148. One image per patient (256 patients / 256 images), so CaseID = patient = image.
# SAE extra pool: BUS-BRA (Zenodo 7730709, CC BY 4.0, 1,875 images / 1,064 patients), images only, labels unread.
DATASETS_ROOT = Path(os.environ.get("DATASETS_ROOT", PROJECT_ROOT / "data"))   # holds BrEaST/, BUS-BRA/, LIDC/, _zips/
BREAST = dict(
    zip=DATASETS_ROOT / "_zips" / "BrEaST-Lesions_USG-images_and_masks-Dec-15-2023.zip",
    xlsx=DATASETS_ROOT / "_zips" / "BrEaST-Lesions-USG-clinical-data-Dec-15-2023.xlsx",
    root=DATASETS_ROOT / "BrEaST",            # extracted PNGs (images + masks; masks are never model input)
    busbra_zip=DATASETS_ROOT / "_zips" / "BUSBRA.zip",
    busbra_root=DATASETS_ROOT / "BUS-BRA",
    results=RESULTS_DIR / "breast",
    ckpts=CKPT_DIR / "breast",
    feats=FEAT_DIR / "breast",

    # ------------------------------------------------ cases and label
    # Keep benign and malignant only ("normal", 4 cases, excluded) -> 252 cases (154 benign / 98 malignant).
    classes=["benign", "malignant"],
    exclude_classification=["normal"],

    # ------------------------------------------------ concepts
    # Rule: a descriptor value with fewer than group_min_cases of the 252 cases is merged a priori into the
    # neighbour named below; a multi-part value is split into its parts ("combined" posterior = shadowing AND
    # enhancement; multi-select margin = one binary head per element). A binary concept whose minority stays
    # below group_min_cases is kept as a DESCRIPTIVE head (trained, reported, never tested).
    # Excluded as concepts (label leakage / not lesion descriptors): BIRADS (the radiologist's malignancy
    # verdict), Interpretation (contains "Suspicion of malignancy"), Diagnosis, Verification (follow-up =>
    # benign), Tissue_composition, Signs, Symptoms, Age.
    group_min_cases=25,
    # head -> ordered value list (index 0 = reference value for attribution; attribution tests the others).
    # 2 + 2*5 + 3 + 2 + 2 + 2 + 2 + 2 = 25 concept probabilities.
    concepts={
        "shape": ["oval/round", "irregular"],                 # round (15) merged into oval
        "margin_circumscribed": ["no", "yes"],
        "margin_indistinct": ["no", "yes"],
        "margin_angular": ["no", "yes"],
        "margin_microlobulated": ["no", "yes"],
        "margin_spiculated": ["no", "yes"],
        "echogenicity": ["hypoechoic", "heterogeneous", "other"],   # other = anechoic 15, isoechoic 12,
                                                                    # complex cystic/solid 11, hyperechoic 9
        "posterior_shadowing": ["no", "yes"],                 # shadowing or combined
        "posterior_enhancement": ["no", "yes"],               # enhancement or combined
        "halo": ["no", "yes"],
        "calcification": ["no", "yes"],                       # in a mass 23 + intraductal 2 + indefinable 2
        "skin_thickening": ["no", "yes"],                     # 15 cases -> descriptive only
    },
    main_heads=["shape", "margin_circumscribed", "margin_indistinct", "echogenicity", "halo", "posterior_shadowing"],
    weak_heads=["margin_angular", "margin_microlobulated", "margin_spiculated", "posterior_enhancement",
                "calcification"],
    descriptive_heads=["skin_thickening"],     # no unit-analysis/attribution test, not in the Bonferroni family

    # ------------------------------------------------ input
    # Whole image (no mask, no lesion box: the mask outline IS the shape/margin annotation, and a box crop leaks
    # size/aspect). PNG -> alpha dropped (transparent background -> black) -> one grey channel -> padded to a
    # square with black (no distortion) -> resized to 224 -> replicated to 3 channels -> ImageNet mean/std.
    img_size=224,
    # Ultrasound augmentation (replaces "strong"): horizontal flip only (the transducer is always at the top,
    # so no vertical flip), rotation, near-square random resized crop, brightness/contrast; no hue/saturation.
    aug=dict(rrc_scale=(0.7, 1.0), rrc_ratio=(0.9, 1.1), hflip_p=0.5, vflip_p=0.0, rotation_deg=15,
             color_jitter=(0.1, 0.1, 0.0, 0.0)),

    # ------------------------------------------------ calipers / markers (decided blind, see breast/markers.py)
    # Detection reads pixels only (no labels). The handling rule is fixed in marker_rule after detection and
    # BEFORE any marker-label association is computed; that association is reported once, for documentation.
    # None = not decided yet -> the training scripts refuse to run.
    # Decided 2026-11-23 after the blind detection (results/breast/data/markers/), before any label association:
    # 0 of 252 images have calipers/markers/text (colour-overlay pixels: none beyond 5 anti-aliased alpha-edge
    # pixels in case 101; cross-template hits: 0; all 7 contact sheets inspected by eye). Rule: nothing masked,
    # nothing excluded. Acquisition traits that are NOT markers - fan-shaped (sector) field of view with a
    # transparent background (31 images) and a bluish device colour map (93 images, median B-R >= 5) - are left
    # in; the single-grey-channel conversion removes the tint. Their label association is reported once, for
    # documentation, together with the (empty) marker association.
    marker_rule="none_found_keep_all",

    # ------------------------------------------------ cross-validation
    # Outer: stratified 5-fold (stratified on benign/malignant), repeated with seeds 0, 1, 2 -> 15 outer test
    # folds. Inner: stratified 80/20 split of each outer training part (same seed) -> inner train / inner val.
    # ALL choices (epoch, CBM lambda, SAE lambda by inner-val FVU, unit selection on inner train, top units on
    # inner train) use inner train / inner val only. The outer test fold is read once, in one final run.
    # The repeat seed is also the training seed of every model in that repeat.
    n_folds=5,
    repeats=[0, 1, 2],
    inner_val_frac=0.2,
    # Stages: classifier + CBM metrics on all 15 folds; SAE, unit analysis and attribution on repeat 0 only.
    sae_repeats=[0],

    # ------------------------------------------------ reporting rules
    # Labels with < ANALYSIS["min_positives"] (10) positives or negatives in a part are skipped there; each
    # concept is reported as "testable in k of 15 folds" (k of 5 for the SAE stages).
    # Pooling across folds (revised 2026-11-23, before any multi-fold result existed): each fold trains its own
    # SAE, so unit indices are NOT comparable across folds and nothing is pooled per unit. Pooling is per CONCEPT
    # CELL (label): per-fold results are summarised as "passes in k of 5 folds" with the mean over folds and a
    # bootstrap interval over folds, plus a "testable in k of N" table. Method in breast/summary.py (shown to the
    # user before it is run).
    # Reference number: diagnosis layer fed the TRUE concept labels (logistic regression, balanced class
    # weights, C = CBM["indep_C"], on the 25 one-hot concept inputs of inner train), scored on inner val with
    # the same balanced accuracy (= the independent CBM's stage 2 on ground truth).
    true_concept_reference=True,
    # Unit-analysis label sets: "full" = all 25 head values one-vs-rest (both sides of a binary head, like the
    # "absent" values on Derm7pt); "grouped" = one positive label per head (the 12 attribution cells + skin).
    # Within-class control = within benign / within malignant.
    # Attribution: concept cells = every value except index 0 of each non-descriptive head = 12 cells.
    # Family per fold = 12 cells x 3 targets (Study 1 probe, joint CBM, independent CBM) = 36;
    # threshold 0.05 / 36 per test, fixed now.
    bonferroni_m=36,

    # ------------------------------------------------ SAE extra pool: duplicate check (label-free)
    # Same method as the HAM10000 check: L2-normalised 512-d features, nearest-neighbour cosine of every BrEaST
    # image against BUS-BRA, flags at >= 0.95 and >= 0.98, calibrated against BUS-BRA same-patient image pairs.
    # Features from ImageNet ResNet-18 (fold-independent). Exact-pixel duplicates are found by hashing.
    # Any BUS-BRA image with cosine >= dup_remove_cos to any BrEaST image, or a pixel-hash match, is removed
    # from the pool for every fold (decided without labels).
    dup_flag_cos=(0.95, 0.98),
    dup_remove_cos=0.95,
    # BUS-BRA overlays (added 2026-11-23, after the sanity fold showed burned-in calipers/text in BUS-BRA; no
    # labels involved): run the SAME detector as for BrEaST (breast/markers.py detect_one: colour pixels
    # > MIN_COLOUR_PX, or >= 1 cross-template hit) on every BUS-BRA image; images where it fires are excluded
    # from the SAE pool for every fold. Fallback fixed now: if fewer than busbra_min_keep images remain, keep
    # all BUS-BRA images (duplicate rule still applied) and note it.
    busbra_exclude_overlays=True,
    busbra_min_keep=500,
    # Result (2026-11-23): the detector fires on 217 of 1,875 BUS-BRA images (all cross hits, no colour); after
    # the duplicate rule 1,634 remain (>= 500, so the overlay rule is applied). A sample of KEPT images shows the
    # detector misses most overlays (small numbered calipers, grey Portuguese text). User decision (option a):
    # accept the rule as fixed and note that it is largely ineffective; no detector change.
    busbra_overlay_decision="a: rule as fixed, noted as largely ineffective",
    # Cross-fold summary method (breast/summary.py, per concept cell, no per-unit pooling) approved 2026-11-23.
    summary_method_approved=True,

    # ------------------------------------------------ training length (changed 2026-11-23)
    # Every model (classifier, joint and independent CBM) trains for 30 epochs; everything else = CLF / CBM,
    # same epoch rule (centre of the best centred 3-epoch moving average on inner val). Changed after looking
    # at the sanity fold r0f0's inner-val training curve (no outer test read): with ~160 inner-train images,
    # 12 epochs is only 60 optimiser steps vs ~156 on Derm7pt, and the classifier's inner-val curve was still
    # rising at epoch 12. The 12-epoch sanity outputs are kept under */breast/_sanity_12ep/. No other change.
    train=dict(CLF, epochs=30, ckpt_name=None),

    # ------------------------------------------------ run state (paused 2026-11-23; a third dataset, WBCAtt, was
    # started and then dropped by the user as not relevant - all its data, code and outputs were deleted)
    # Paused cleanly via results/breast/PAUSE (checked at the start of each fold; nothing killed).
    # DONE (all 5 models + chosen lambda + true-concept reference, 30 epochs): r0f0-r0f4, r1f0-r1f4, r2f0-r2f2.
    # NOT STARTED: training r2f3, r2f4; repeat-0 features, SAE, units, attribution (r0f0-r0f4); summary.py.
    # To resume: delete results/breast/PAUSE, then `bash breast/run_all.sh train` (skips the 13 done
    # folds), `bash breast/run_all.sh sae`, `python -m breast.summary`. No finished stage is rerun.
    # 2026-11-23 (later): resumed; all 15 folds trained; repeat-0 SAE/units/attribution done for r0f0-r0f2,
    # paused again cleanly before r0f3 (PAUSE file), then resumed for r0f3, r0f4 + summary.py because the
    # unattended LIDC chain waits for BrEaST to finish (see results/lidc/DEVIATIONS.md item 1).
    run_state="DONE 2026-11-23: 15/15 folds trained; repeat-0 SAE/units/attribution r0f0-r0f4 done; summary.py done (results/breast/summary/)",
)


# ================================================================ LIDC-IDRI (second dataset, replaces WBCAtt/TN5000)
# Written 2026-11-23 BEFORE any LIDC subset, split, count or crop was computed.
# Source: TCIA LIDC-IDRI (CC BY 3.0; cite Armato et al. 2011, Med Phys 38:915, the TCIA dataset DOI
# 10.7937/K9/TCIA.2015.LO9QL9SX and Clark et al. 2013). Annotations: the LIDC XML (results/lidc/data/
# LIDC-XML-only.zip, 9.0 MB) as parsed into pylidc 0.2.3's bundled SQLite (GitHub commit 2cb87f1; imported via
# lidc/_compat.py, which only supplies pkg_resources.resource_filename). DICOMs are read with pydicom.
LIDC = dict(
    root=DATASETS_ROOT / "LIDC",                 # streaming area (per-batch DICOMs, deleted after cropping)
    crops=DATASETS_ROOT / "LIDC" / "crops",      # saved crops (.npy) - the only image data kept
    results=RESULTS_DIR / "lidc",
    ckpts=CKPT_DIR / "lidc",
    feats=FEAT_DIR / "lidc",
    min_free_gb_c=10,                            # abort any download/crop step if C: drops below this

    # ------------------------------------------------ subset (label-free)
    # All LIDC-IDRI patients (CT series list from the TCIA REST API, sizes = sum of the patient's CT series
    # FileSize), sorted by patient ID, permuted with numpy default_rng(0); patients are added in that order
    # while the cumulative size stays <= subset_max_bytes (stop at the first patient that would pass it).
    # A patient's download = all of its CT series.
    subset_seed=0,
    subset_max_bytes=40e9,
    # Computed 2026-11-23 by lidc/meta.py (label-free): 302 patients, 306 CT series, 39.97 GB (TCIA FileSize),
    # in sampling order.
    subset_patients=["LIDC-IDRI-0740", "LIDC-IDRI-0477", "LIDC-IDRI-0638", "LIDC-IDRI-0163", "LIDC-IDRI-0748",
        "LIDC-IDRI-0966", "LIDC-IDRI-0355", "LIDC-IDRI-0902", "LIDC-IDRI-0714", "LIDC-IDRI-0221",
        "LIDC-IDRI-0452", "LIDC-IDRI-0724", "LIDC-IDRI-0255", "LIDC-IDRI-0397", "LIDC-IDRI-0541",
        "LIDC-IDRI-0325", "LIDC-IDRI-0082", "LIDC-IDRI-0202", "LIDC-IDRI-0973", "LIDC-IDRI-0925",
        "LIDC-IDRI-0376", "LIDC-IDRI-0817", "LIDC-IDRI-0235", "LIDC-IDRI-0327", "LIDC-IDRI-0820",
        "LIDC-IDRI-0332", "LIDC-IDRI-0026", "LIDC-IDRI-0272", "LIDC-IDRI-0037", "LIDC-IDRI-0660",
        "LIDC-IDRI-0623", "LIDC-IDRI-0145", "LIDC-IDRI-0923", "LIDC-IDRI-0009", "LIDC-IDRI-0592",
        "LIDC-IDRI-0165", "LIDC-IDRI-0723", "LIDC-IDRI-0777", "LIDC-IDRI-0393", "LIDC-IDRI-0159",
        "LIDC-IDRI-0624", "LIDC-IDRI-0474", "LIDC-IDRI-0910", "LIDC-IDRI-0085", "LIDC-IDRI-0919",
        "LIDC-IDRI-0807", "LIDC-IDRI-0759", "LIDC-IDRI-0577", "LIDC-IDRI-0107", "LIDC-IDRI-0070",
        "LIDC-IDRI-0223", "LIDC-IDRI-0986", "LIDC-IDRI-0893", "LIDC-IDRI-0431", "LIDC-IDRI-0529",
        "LIDC-IDRI-0821", "LIDC-IDRI-0276", "LIDC-IDRI-0271", "LIDC-IDRI-0933", "LIDC-IDRI-0339",
        "LIDC-IDRI-0003", "LIDC-IDRI-0207", "LIDC-IDRI-0880", "LIDC-IDRI-0856", "LIDC-IDRI-0101",
        "LIDC-IDRI-0901", "LIDC-IDRI-0118", "LIDC-IDRI-0708", "LIDC-IDRI-0674", "LIDC-IDRI-0584",
        "LIDC-IDRI-0448", "LIDC-IDRI-0732", "LIDC-IDRI-0348", "LIDC-IDRI-0951", "LIDC-IDRI-0075",
        "LIDC-IDRI-0275", "LIDC-IDRI-0367", "LIDC-IDRI-0606", "LIDC-IDRI-0682", "LIDC-IDRI-0127",
        "LIDC-IDRI-0637", "LIDC-IDRI-0648", "LIDC-IDRI-0650", "LIDC-IDRI-0047", "LIDC-IDRI-0854",
        "LIDC-IDRI-0190", "LIDC-IDRI-0875", "LIDC-IDRI-0991", "LIDC-IDRI-0013", "LIDC-IDRI-0644",
        "LIDC-IDRI-0054", "LIDC-IDRI-0315", "LIDC-IDRI-0662", "LIDC-IDRI-0402", "LIDC-IDRI-0383",
        "LIDC-IDRI-0210", "LIDC-IDRI-0562", "LIDC-IDRI-0336", "LIDC-IDRI-0781", "LIDC-IDRI-0641",
        "LIDC-IDRI-0578", "LIDC-IDRI-0600", "LIDC-IDRI-0451", "LIDC-IDRI-0586", "LIDC-IDRI-0422",
        "LIDC-IDRI-0750", "LIDC-IDRI-0342", "LIDC-IDRI-0881", "LIDC-IDRI-0969", "LIDC-IDRI-0831",
        "LIDC-IDRI-0470", "LIDC-IDRI-0800", "LIDC-IDRI-1011", "LIDC-IDRI-0744", "LIDC-IDRI-0523",
        "LIDC-IDRI-0454", "LIDC-IDRI-0994", "LIDC-IDRI-0294", "LIDC-IDRI-0513", "LIDC-IDRI-0940",
        "LIDC-IDRI-0812", "LIDC-IDRI-0634", "LIDC-IDRI-0461", "LIDC-IDRI-0568", "LIDC-IDRI-0200",
        "LIDC-IDRI-0331", "LIDC-IDRI-0731", "LIDC-IDRI-0794", "LIDC-IDRI-0195", "LIDC-IDRI-0776",
        "LIDC-IDRI-0870", "LIDC-IDRI-0696", "LIDC-IDRI-0779", "LIDC-IDRI-0266", "LIDC-IDRI-0352",
        "LIDC-IDRI-0479", "LIDC-IDRI-0106", "LIDC-IDRI-0029", "LIDC-IDRI-0209", "LIDC-IDRI-0791",
        "LIDC-IDRI-0391", "LIDC-IDRI-0148", "LIDC-IDRI-0142", "LIDC-IDRI-0299", "LIDC-IDRI-0938",
        "LIDC-IDRI-0358", "LIDC-IDRI-0546", "LIDC-IDRI-0943", "LIDC-IDRI-0069", "LIDC-IDRI-0643",
        "LIDC-IDRI-0598", "LIDC-IDRI-0213", "LIDC-IDRI-0050", "LIDC-IDRI-0435", "LIDC-IDRI-0488",
        "LIDC-IDRI-0187", "LIDC-IDRI-0574", "LIDC-IDRI-0889", "LIDC-IDRI-0608", "LIDC-IDRI-0099",
        "LIDC-IDRI-0631", "LIDC-IDRI-0386", "LIDC-IDRI-0863", "LIDC-IDRI-0449", "LIDC-IDRI-0420",
        "LIDC-IDRI-0486", "LIDC-IDRI-0472", "LIDC-IDRI-0663", "LIDC-IDRI-0540", "LIDC-IDRI-0356",
        "LIDC-IDRI-0361", "LIDC-IDRI-0408", "LIDC-IDRI-0441", "LIDC-IDRI-0967", "LIDC-IDRI-0822",
        "LIDC-IDRI-0360", "LIDC-IDRI-0283", "LIDC-IDRI-0580", "LIDC-IDRI-0090", "LIDC-IDRI-0071",
        "LIDC-IDRI-0095", "LIDC-IDRI-0553", "LIDC-IDRI-0418", "LIDC-IDRI-0014", "LIDC-IDRI-0516",
        "LIDC-IDRI-0027", "LIDC-IDRI-0032", "LIDC-IDRI-0020", "LIDC-IDRI-0414", "LIDC-IDRI-0154",
        "LIDC-IDRI-0464", "LIDC-IDRI-0113", "LIDC-IDRI-0975", "LIDC-IDRI-0795", "LIDC-IDRI-0757",
        "LIDC-IDRI-0161", "LIDC-IDRI-0405", "LIDC-IDRI-0864", "LIDC-IDRI-0689", "LIDC-IDRI-0247",
        "LIDC-IDRI-0055", "LIDC-IDRI-0769", "LIDC-IDRI-0122", "LIDC-IDRI-0959", "LIDC-IDRI-0240",
        "LIDC-IDRI-0715", "LIDC-IDRI-0100", "LIDC-IDRI-0057", "LIDC-IDRI-0871", "LIDC-IDRI-0337",
        "LIDC-IDRI-0316", "LIDC-IDRI-0024", "LIDC-IDRI-0874", "LIDC-IDRI-0362", "LIDC-IDRI-0137",
        "LIDC-IDRI-0536", "LIDC-IDRI-0481", "LIDC-IDRI-0182", "LIDC-IDRI-0668", "LIDC-IDRI-0915",
        "LIDC-IDRI-0694", "LIDC-IDRI-0246", "LIDC-IDRI-0174", "LIDC-IDRI-0879", "LIDC-IDRI-0963",
        "LIDC-IDRI-0496", "LIDC-IDRI-0125", "LIDC-IDRI-0590", "LIDC-IDRI-0378", "LIDC-IDRI-0301",
        "LIDC-IDRI-0604", "LIDC-IDRI-0593", "LIDC-IDRI-0547", "LIDC-IDRI-0403", "LIDC-IDRI-0687",
        "LIDC-IDRI-0482", "LIDC-IDRI-0984", "LIDC-IDRI-0531", "LIDC-IDRI-0983", "LIDC-IDRI-0196",
        "LIDC-IDRI-0143", "LIDC-IDRI-0599", "LIDC-IDRI-0112", "LIDC-IDRI-0151", "LIDC-IDRI-0104",
        "LIDC-IDRI-0636", "LIDC-IDRI-0695", "LIDC-IDRI-0006", "LIDC-IDRI-0094", "LIDC-IDRI-0970",
        "LIDC-IDRI-0469", "LIDC-IDRI-0139", "LIDC-IDRI-0078", "LIDC-IDRI-0328", "LIDC-IDRI-0686",
        "LIDC-IDRI-0368", "LIDC-IDRI-0046", "LIDC-IDRI-1002", "LIDC-IDRI-0535", "LIDC-IDRI-0298",
        "LIDC-IDRI-0224", "LIDC-IDRI-0883", "LIDC-IDRI-0434", "LIDC-IDRI-0419", "LIDC-IDRI-0649",
        "LIDC-IDRI-0852", "LIDC-IDRI-0320", "LIDC-IDRI-0780", "LIDC-IDRI-0515", "LIDC-IDRI-0510",
        "LIDC-IDRI-0447", "LIDC-IDRI-0944", "LIDC-IDRI-0359", "LIDC-IDRI-0886", "LIDC-IDRI-0286",
        "LIDC-IDRI-0743", "LIDC-IDRI-0199", "LIDC-IDRI-0519", "LIDC-IDRI-0373", "LIDC-IDRI-0839",
        "LIDC-IDRI-0602", "LIDC-IDRI-0827", "LIDC-IDRI-0502", "LIDC-IDRI-0487", "LIDC-IDRI-0453",
        "LIDC-IDRI-0400", "LIDC-IDRI-0064", "LIDC-IDRI-0222", "LIDC-IDRI-0217", "LIDC-IDRI-0559",
        "LIDC-IDRI-0960", "LIDC-IDRI-0476", "LIDC-IDRI-0958", "LIDC-IDRI-0917", "LIDC-IDRI-0997",
        "LIDC-IDRI-0141", "LIDC-IDRI-0166", "LIDC-IDRI-0293", "LIDC-IDRI-1007", "LIDC-IDRI-0263",
        "LIDC-IDRI-0438", "LIDC-IDRI-0292"],
    subset_bytes=39974277916,

    # ------------------------------------------------ nodules
    # pylidc Scan.cluster_annotations() (default tolerance) -> nodules; keep a nodule if it has >= 3 radiologist
    # annotations and diameter >= 3 mm (diameter = mean of the annotations' pylidc `diameter`).
    min_readers=3,
    min_diameter_mm=3.0,
    # Concept value = median of the readers' ratings, rounded half up.
    concepts=["subtlety", "internalStructure", "calcification", "sphericity", "margin", "lobulation",
              "spiculation", "texture"],
    # Malignancy: median rating; median 3 dropped; benign = 1 or 2, malignant = 4 or 5.
    # OPEN QUESTION (asked before use): with an even number of readers the median can be 2.5 or 3.5; whether it
    # is rounded half up first (2.5 -> 3 dropped, 3.5 -> 4 malignant) or the halves are dropped is not fixed by
    # the rule. Both versions are reported; nothing downstream runs until the user decides.
    malignancy_rounding=None,
    # OPEN QUESTION: internalStructure (1 soft tissue, 2 fluid, 3 fat, 4 air) and calcification (1 popcorn,
    # 2 laminated, 3 solid, 4 non-central, 5 central, 6 absent) are categorical codes, so a median and an
    # "adjacent rating" merge are not meaningful for them. Applied as written for the report; flagged.

    # ------------------------------------------------ input (no mask, no box, no annotation data as input)
    # 2D crop centred on the nodule centroid (mean of its annotations' pylidc centroids, mapped to physical
    # z), fixed 64 x 64 mm in-plane (crop size never encodes nodule size), lung window HU [-1000, 400] -> [0,1],
    # 3 channels = the slice nearest the centroid z and the slices one INDEX above and below, resized to 224.
    # Regions outside the scan are padded with -1000 HU (air). Masks/contours are used only for the centroid.
    crop_mm=64.0,
    hu_window=(-1000.0, 400.0),
    slice_offsets=(-1, 0, 1),
    img_size=224,

    # ------------------------------------------------ splits (label-free)
    # Patient level over the subset patients, numpy default_rng(0) permutation of the sorted patient list,
    # first 70% train, next 15% val, rest test. All nodules of a patient share its split. Never adjusted.
    split_seed=0,
    split_frac=(0.70, 0.15, 0.15),

    # ------------------------------------------------ concept grouping (counts on train + val only)
    # A concept value with < 10 nodules in train OR val merges into its lower neighbour rating (the lowest
    # value merges upward); repeat until stable; a concept left with one value is dropped.
    group_min=10,

    # ------------------------------------------------ streaming
    batch_patients=5,
    seeds=[0, 1, 2],

    # ================================================ DECISIONS 2026-11-23 (rule changed after seeing counts, no model run yet, no outcomes used)
    # Each item below REPLACES the corresponding rule above; where both exist, these win.
    # (scope) Download ALL LIDC-IDRI patients (minus the 5 excluded below), streamed in batches, 8 parallel
    #   connections (throughput test: 1 conn 1.55 MB/s, 4 conn 3.57, 8 conn 7.00 MB/s as zipped, no errors).
    #   Order: the 302 subset patients first (subset order), then the remaining patients in the same seed-0
    #   permutation order. subset_patients/subset_bytes above are kept only as the processing order.
    scope="all",
    parallel_connections=8,
    # (split) Re-drawn: patient level, 70/15/15, numpy default_rng(0) permutation of the sorted list of ALL
    #   downloaded patients (independent of any label). Replaces the subset split.
    split_scope="all_downloaded_patients",
    # (1) Malignancy = MEAN of the readers' malignancy ratings: < 3 benign, > 3 malignant, exactly 3 dropped.
    #   Replaces the median rule; malignancy_rounding is not used.
    malignancy_rule="mean",
    # (2) Grouping: a value with < 10 nodules in train OR val merges into the ADJACENT value with more TRAIN
    #   nodules (ties -> the lower one); repeat until every value has >= 10 in train and val; a concept left
    #   with one value is dropped. Counts from train and val only.
    group_merge="adjacent_more_train_ties_lower",
    # (3) internalStructure dropped. Calcification binary: present if at least half of the readers rated
    #   anything other than 6 (absent). No medians / adjacent merges of category codes.
    concepts_final=["subtlety", "calcification", "sphericity", "margin", "lobulation", "spiculation", "texture"],
    ordinal_concepts=["subtlety", "sphericity", "margin", "lobulation", "spiculation", "texture"],  # median, round half up
    calcification_rule="present if >= half of readers rated != 6",
    # (4) Excluded patients (pylidc cluster_annotations failed: 'Failed to reduce all groups to <= 4
    #   Annotations'). Not downloaded, not re-clustered.
    exclude_patients=["LIDC-IDRI-0055", "LIDC-IDRI-0137", "LIDC-IDRI-0332", "LIDC-IDRI-0608", "LIDC-IDRI-0863"],
    # 2026-11-23 user decision: 9 further clustering failures excluded exactly like the first 5 (not downloaded,
    # not re-clustered). They KEEP their split assignment (split_all.json drawn over the 1,005 non-excluded-5).
    exclude_patients_more=["LIDC-IDRI-0092", "LIDC-IDRI-0204", "LIDC-IDRI-0252", "LIDC-IDRI-0340", "LIDC-IDRI-0366",
                           "LIDC-IDRI-0404", "LIDC-IDRI-0815", "LIDC-IDRI-0865", "LIDC-IDRI-0942"],
    # (5) Channels = the slices nearest to z - 2 mm, z, z + 2 mm in PHYSICAL position (replaces slice_offsets).
    #   Flag in metadata when the side slice equals the centre slice or misses its target by > 1.0 mm.
    slice_offsets_mm=(-2.0, 0.0, 2.0),
    slice_flag_tol_mm=1.0,
    # Streaming: batches of 8 patients (one per connection); all annotation clusters of a patient are cropped
    #   (included flag stored), so excluded nodules of TRAIN patients are available for the SAE pool later;
    #   val/test excluded nodules are never used. Resume log: results/lidc/data/stream_done.jsonl.
    batch_patients_all=8,
    free_space_log_every_batches=20,

    # ================================================ UNATTENDED RUN (written 2026-11-23, before the data report exists)
    # Gates checked after lidc/datareport.py; training starts only if ALL hold (else results/lidc/STOPPED.md):
    gates=dict(
        min_labelled_train=300,          # (a) labelled train nodules
        min_malignant_val=40,            # (a) malignant val nodules
        min_concepts_surviving=4,        # (b) concepts left after the grouping rule
        min_free_gb_c=10,                # (c) free space on C:
        no_train_val_exact_dup=True,     # (d) no MD5-identical crop in both train and val (test dups only reported)
    ),
    # Final-run reporting (never at training stage): test metrics with and without cross-split exact duplicates.
    # Step 5 (fixed by lidc/fix_cells.py BEFORE any model trains, written below as cells_fixed):
    #   reference value per concept = the most frequent GROUPED value among labelled TRAIN nodules (counts of the
    #   concept only, no malignancy used; ties -> lower value). Calcification reference = 0 (absent) if it survives.
    #   attribution cells = surviving grouped values except the reference, summed over surviving concepts;
    #   bonferroni_m = n_cells x n_targets, n_targets = 3 (Study 1 probe, joint CBM, independent CBM); per seed.
    n_attr_targets=3,
    # fixed by lidc/fix_cells.py before any LIDC model trained:
    cells_fixed={"concepts": ["subtlety", "calcification", "sphericity", "margin", "lobulation", "spiculation", "texture"], "vocab": {"subtlety": [3, 4, 5], "calcification": [0, 1], "sphericity": [3, 4, 5], "margin": [3, 4, 5], "lobulation": [1, 2, 3], "spiculation": [1, 2, 3], "texture": [4, 5]}, "reference": {"subtlety": 5, "calcification": 0, "sphericity": 4, "margin": 5, "lobulation": 1, "spiculation": 1, "texture": 5}, "cells": ["subtlety=3", "subtlety=4", "calcification=1", "sphericity=3", "sphericity=5", "margin=3", "margin=4", "lobulation=2", "lobulation=3", "spiculation=2", "spiculation=3", "texture=4"], "n_cells": 12, "n_targets": 3, "bonferroni_m": 36, "formula": "m = n_cells (12) x n_targets (3) = 36; threshold 0.05/36", "n_null": 1000, "n_null_raised": False},
    # Step 6 training (= BrEaST settings): CLF with 30 epochs for every model, AdamW, cosine, 1 warm-up epoch,
    # AMP, class-weighted CE, centred 3-epoch moving-average epoch pick on VAL, seeds 0/1/2; joint CBM lambda
    # 0.1/1/10 and independent CBM, dx lr 1e-2, concept heads class-weighted with weights capped at 10, lambda =
    # max mean val score over seeds (score = 0.5*(dx bal acc + mean concept bal acc)).
    train=dict(CLF, epochs=30, ckpt_name=None),
    # Augmentation on the [0,1] crops: horizontal + vertical flip, rotation <= 10 deg, random resized crop
    # scale (0.85, 1.0) ratio (0.95, 1.05), brightness/contrast 0.05 (mild; density is a concept); no other
    # intensity change. Then ImageNet mean/std.
    aug=dict(hflip_p=0.5, vflip_p=0.5, rotation_deg=10, rrc_scale=(0.85, 1.0), rrc_ratio=(0.95, 1.05),
             brightness=0.05, contrast=0.05),
    # SAE: same grid / epochs / normalisation as config.SAE; rule: sparsest val L0 with val FVU <= 0.20; pool =
    # train crops (clean) + 30 augmented views of them + crops of EXCLUDED nodules (mean malignancy 3, or < 3
    # readers, or < 3 mm) of TRAIN-split patients only. Nothing from val/test patients (asserted).
    sae_aug_views=30,
    # Attribution: n_null = 1,000 firing-matched random sets (user setting). If the smallest attainable
    # p = 1/(n_null+1) is above the Bonferroni threshold 0.05/m (no cell could ever pass), n_null is raised to
    # 10,000 (the Derm7pt/BrEaST value) - decided now, checked at step 5, logged in DEVIATIONS.md if it fires.
    attr_n_null=1000,
    attr_n_null_fallback=10000,
    # Retry policy: each stage is resumed automatically up to 3 times after a crash / memory-guard stop.
    stage_retries=3,
)

# ---------------------------------------------------------------------------------------------------------------
# LIDC SHAPE (secondary analysis; pre-registered 2026-11-26 BEFORE any code ran, user approved "A + B, LIDC first,
# 3D later"). Main LIDC results stay locked; this does not replace them. TEST split never read (train/val only).
# Masks = each reader's LIDC outline (pylidc contours, offline). Inclusion contours filled, exclusion contours
# removed. Nodules/patients/split/grouping identical to the main LIDC analysis (lidc.table.analysis()).
# ---------------------------------------------------------------------------------------------------------------
LIDC_SHAPE = dict(
    results=LIDC["results"] / "shape",
    masks=LIDC["root"] / "masks",            # per crop: uint8 3 x 224 x 224, value = 100 x fraction of readers
    primary_concepts=["sphericity", "margin", "lobulation", "spiculation"],   # shape concepts; others reported too
    # --- A: shape features from the reader outlines (upper bound: needs a contour at inference) -------------
    # Per reader, 3D (mm): volume, surface area, diameter, sphericity = pi^(1/3)(6V)^(2/3)/A, solidity (V / convex
    # hull V), extent (V / bbox V), elongation sqrt(l2/l1), flatness sqrt(l3/l1) (PCA of voxel coords).
    # Per reader, 2D on the reader's largest-area slice: circularity 4piA/P^2, solidity, convexity (hull perimeter /
    # perimeter), eccentricity, radial-distance CV, radial roughness (share of radial-profile FFT power above the
    # 8th harmonic), number of concavities deeper than 10% of the equivalent radius.
    # Nodule feature = mean over its readers. log1p for volume / surface / diameter.
    # Models (per concept, grouped values as in the main analysis): standardise -> multinomial logistic
    # regression, class_weight balanced; C from {0.01, 0.1, 1, 10} by 5-fold patient-grouped CV on TRAIN
    # (balanced accuracy); fit on all train; report VAL balanced accuracy.
    #   A1 shape features only (deterministic)
    #   A2 frozen joint CBM (chosen lambda) 512-d features only, per seed  (fair same-protocol baseline)
    #   A3 A2 + shape features, per seed
    #   also: malignancy from shape features only (val bal acc / AUC), for context.
    a_C_grid=[0.01, 0.1, 1, 10], a_cv_folds=5, a_hf_harmonic=8, a_concavity_depth=0.10,
    # --- B: joint CBM + auxiliary segmentation head (deployable: no mask at inference) -----------------------
    # Same as the main joint CBM (lambda fixed to the chosen value 0.1, all CLF/aug settings, 30 epochs, 3 seeds,
    # smoothed val-score epoch pick). Extra head: 1x1 conv on ResNet layer3 (14x14) -> 3 maps (one per input
    # slice), upsampled to 56x56; target = reader-fraction mask area-downsampled to 56x56 (soft); loss = BCE +
    # soft Dice; total = CE_dx + lambda*concept CE + mu*seg. Geometric augmentation applied identically to the mask.
    # mu from {0.1, 1} by max mean val score over seeds (same rule as lambda). Val Dice reported as a sanity check.
    b_lambda=0.1, b_mu_grid=[0.1, 1.0], b_out=56,
    # --- Decision rule (fixed now) ------------------------------------------------------------------------
    # A method "improves" a concept over the main joint CBM heads if val balanced accuracy is higher in 3/3 seeds
    # (paired by seed; A1 is compared to every seed) AND the mean gain is >= 0.02. Anything else = "no clear gain".
    min_gain=0.02,
    # 2026-11-26, after B ran: B's segmentation head never learned (val Dice ~0.01-0.04; layer3 is 14x14 and the
    # median nodule is 0.76% of the crop). B is reported as a FAILED DESIGN (results/lidc/shape/REPORT.md).
    # User decision: "2 then 1" = report B failed, do BrEaST A, then a POST-HOC B2 with a higher-resolution
    # decoder (labelled post-hoc: chosen because the Dice sanity check failed, after B's concept results were seen).
    b_status="failed_design",
    # B2 (POST-HOC, written before it runs): same as B except the head. Decoder = FPN-style: 1x1 lateral convs on
    # layer1 (56x56), layer2 (28x28), layer3 (14x14) to 64 channels, top-down bilinear upsample + add, 3x3 conv
    # (64) + ReLU + 1x1 conv -> 3 maps at 56x56. Same loss, lambda 0.1, mu grid {0.1, 1}, 3 seeds, 30 epochs,
    # epoch pick and mu rule as B. Sanity gate: mean val centre-slice Dice at the picked epochs >= 0.50 for the
    # chosen mu; if not, B2 is reported as failed too and its concept numbers are not interpreted.
    # Same decision rule (3/3 seeds and mean gain >= 0.02 vs the main joint head).
    b2_channels=64, b2_min_dice=0.50,
)

# ---------------------------------------------------------------------------------------------------------------
# BREAST SHAPE (secondary; pre-registered 2026-11-26 before any code ran; same idea as LIDC_SHAPE part A).
# Outer test folds never read: everything is inner train -> inner val, per fold, as in the main BrEaST analysis.
# Mask = datasets/BrEaST/caseNNN_tumor.png (alpha composited on black, grey > 127). Masks are NOT model input in
# the main analysis; here they are an UPPER BOUND (the outline encodes shape/margin, which a new image would lack).
# Features (mm via pixel_size_cm): log area, log perimeter, circularity, solidity, convexity, eccentricity,
# extent, width/height ratio in image axes, radial-distance CV, radial roughness (FFT power above the 8th
# harmonic), number of concavities deeper than 10% of the equivalent radius, number of mask components.
# Contour features use the largest component.
#   A1 shape features only: all 15 folds. C from {0.01, 0.1, 1, 10} by 5-fold stratified CV on inner train.
#   A2 frozen joint-CBM features / A3 A2 + shape: repeat 0 only (5 folds; features exist only there), using the
#      fold's chosen-lambda joint CBM.
#   Compared with the main joint CBM head (fold's chosen lambda), paired by fold.
#   Also: malignancy from shape features only (inner-val bal acc / AUC, 15 folds), for context.
# Decision rule: "improves" = better than the joint head in >= 80% of the paired folds (12/15 for A1, 4/5 for
# A2/A3) AND mean gain >= 0.02. Primary heads: shape, margin_circumscribed, margin_indistinct (main heads about
# the outline); weak margin heads (angular, microlobulated, spiculated) reported descriptively; others reported.
# Part B for BrEaST: NOT run with the failed LIDC head; it runs only with the post-hoc B2 decoder, after LIDC B2.
# ---------------------------------------------------------------------------------------------------------------
BREAST_SHAPE = dict(
    results=BREAST["results"] / "shape",
    primary_heads=["shape", "margin_circumscribed", "margin_indistinct"],
    descriptive_heads=["margin_angular", "margin_microlobulated", "margin_spiculated"],
    C_grid=[0.01, 0.1, 1, 10], cv_folds=5, hf_harmonic=8, concavity_depth=0.10, mask_threshold=127,
    min_frac_folds_better=0.8, min_gain=0.02,
)

# ---------------------------------------------------------------------------------------------------------------
# LIDC HEADS (concept-head improvement study). POST HOC / SECONDARY; the primary LIDC results stay exactly as
# they are. Written 2026-11-26 BEFORE anything in this study ran (user spec, unattended). VAL only, test never
# read. Same patients, splits, concept grouping (lidc.table.analysis()), 3 seeds (0, 1, 2).
# Baseline = the existing main joint CBM runs at lambda 0.1 (results/lidc/runs/joint_lam0.1_seed*), not retrained.
# Every variant = baseline recipe (config.LIDC train/aug, lambda 0.1, dx lr 1e-2, concept class weights capped at
# 10, 30 epochs, AMP, smoothed val-score epoch pick, score = 0.5*(dx bal acc + mean concept bal acc)) with ONE
# change. Concepts are always evaluated against the consensus (grouped) label, balanced accuracy.
# ---------------------------------------------------------------------------------------------------------------
LIDC_HEADS = dict(
    results=LIDC["results"] / "heads",
    ckpts=LIDC["ckpts"] / "heads",
    baseline_lambda=0.1,
    # 0. Reader ceiling (val, included labelled nodules; all have >= 3 readers): for each concept and each reader of
    # a nodule, the reader's rating vs the consensus of the OTHER readers, computed with the main rule (ordinal:
    # round-half-up of the median; calcification: present if >= half of the other readers rate != 6), both grouped
    # with the main grouping maps. All (reader, nodule) pairs are pooled -> balanced accuracy (= averaged over
    # readers and nodules). An individual rating value absent from a grouping map (e.g. sphericity 1, never a
    # consensus value) is mapped like its nearest mapped value (ties -> lower).
    # Variants (each alone vs the baseline, 3 seeds):
    # V1: 32 mm field of view: the central 32 mm of the 64 mm crop (same 3 physical slices, same centre), resized
    #     to 224 (bilinear). Taken from the stored crops (0.286 mm/px, finer than the CT voxels, so no information
    #     is lost vs re-cropping the DICOMs; logged in DEVIATIONS.md).
    # V2: the 64 mm crop resized to 448 (bilinear, from the stored 224 crops; same reasoning), RandomResizedCrop to
    #     448. Batch size: 32 if one training step fits in GPU memory, else 16, else 8 (probe before training).
    # V3: ordinal CORAL heads for subtlety, sphericity, margin, lobulation, spiculation, texture (one shared score
    #     + K-1 thresholds per concept); loss = BCE on each "y > k" task, each sample weighted by the (capped) class
    #     weight of its consensus value; prediction = number of P(y > k) > 0.5; the diagnosis layer sees the implied
    #     class probabilities (differences of cumulative probabilities, clipped at 0). Calcification stays softmax CE.
    # V4: reader-level soft targets: target = distribution of the individual readers' grouped ratings (calcification:
    #     share of readers rating != 6); loss = class-weighted soft cross-entropy (= KL up to a constant), weights as
    #     the baseline; evaluation vs the consensus label.
    # V5: RadImageNet ResNet-50 backbone (MONAI/checkpoints RadImageNet-ResNet50_notop.pth on Hugging Face, public,
    #     no form/account) with the baseline recipe; 2048-d features; ImageNet mean/std input normalisation. Keras
    #     conversion: conv biases folded into the following BatchNorm running mean, stride on the first 1x1 conv of
    #     each downsampling block (Keras layout). Batch size probe as V2.
    # Combination: one run combining every variant that passes the overall rule. Fixed combination semantics:
    #     V1+V2 = central 32 mm at 448; V3+V4 = CORAL heads with soft cumulative targets P_readers(y > k);
    #     V5 + anything = RadImageNet backbone with those changes. If no variant passes, no combination run.
    # Decision rule (fixed now): a variant IMPROVES a concept if its mean val bal acc over 3 seeds is >= 0.03 above
    # the baseline mean AND above the baseline in >= 2 of 3 seeds (paired by seed). A variant is a SUCCESS if it
    # improves >= 2 of the 5 weak concepts (spiculation, lobulation, subtlety, margin, sphericity) AND its mean
    # malignancy val bal acc is not more than 0.02 below the baseline mean.
    # SAE / units / attribution are NOT rerun, except for a variant that is a success: then the main LIDC
    # pipeline (same pre-declared rules: SAE FVU <= 0.20 sparsest, unit thresholds/controls, attribution cells,
    # Bonferroni, n_null) runs on that variant's 3 seeds.
    variants=["V1", "V2", "V3", "V4", "V5"],
    ordinal=["subtlety", "sphericity", "margin", "lobulation", "spiculation", "texture"],
    weak=["spiculation", "lobulation", "subtlety", "margin", "sphericity"],
    v1_fov_mm=32, v2_size=448, batch_probe=[32, 16, 8],
    radimagenet_weights=DATASETS_ROOT / "_weights" / "radimagenet" / "RadImageNet-ResNet50_notop.pth",
    min_gain=0.03, min_seeds_better=2, min_weak_improved=2, max_dx_drop=0.02,
    # 2026-11-27, user decision BEFORE the rerun: V5 attempt 1 diverged to NaN under AMP (fp16); the run then hung
    # after a memory-guard stop and was killed with user approval. ONE rerun of V5 in full precision (fp32, AMP off),
    # everything else unchanged (recipe, seeds, batch probe 32/16/8, decision rule). Runs beside the plant study,
    # so it is capped at 55% of GPU memory and 2 loader workers (no effect on the method). The partial AMP run is
    # archived to results/lidc/heads/runs/_V5_amp_failed/. If it fails again, V5 is reported as failed.
    v5_rerun=dict(amp=False, gpu_mem_fraction=0.55, num_workers=2),
)

# ---------------------------------------------------------------------------------------------------------------
# LIDC PLANT (audit power study with a planted signal). SECONDARY, POST HOC. Written 2026-11-26 BEFORE anything in
# this study ran (user spec, unattended). Primary results untouched. Same patients/split/grouping
# (lidc.table.analysis(): train/val only; the test split is never read), joint CBM recipe of the primary
# (config.LIDC train/aug, lambda 0.1, concept heads class-weighted capped at 10, 30 epochs, smoothed val-score
# epoch pick), CBM seeds 0/1/2. No mask, box or annotation is model input.
# ---------------------------------------------------------------------------------------------------------------
LIDC_PLANT = dict(
    results=LIDC["results"] / "plant",
    ckpts=LIDC["ckpts"] / "plant",
    feats=LIDC["feats"] / "plant",
    lam=0.1,
    cbm_seeds=[0, 1, 2],
    # ---- planted concept P (binary, 8th head "planted", values [0, 1], reference value 0) --------------------
    # Assignment at nodule level, stored with assign_seed (results/lidc/plant/assign_<phase>.csv), all views of a
    # nodule share P. Phase 1: P ~ Bernoulli(0.5) independent of everything. Also assigned (Bernoulli 0.5) to the
    # unlabelled extra-pool clusters of train patients that enter the SAE pool.
    assign_seed=20261126,
    # Pattern: 12x12 px, Gaussian window sigma 3 px x cosine grating at 45 deg (direction (1,1)/sqrt2), wavelength
    # 4 px, coordinates centred at 5.5; normalised so max |pattern| = 1; x <- clip(x + a * pattern, 0, 1) on all 3
    # channels. Added to the final 224x224 [0,1] tensor AFTER augmentation (so flips/rotations never change its
    # shape or orientation) and before ImageNet normalisation. Patch centre c: patch fully inside (c in [6, 218])
    # and Euclidean distance from (112, 112) >= 56 px; rejection sampling.
    # Position: training loads -> fresh random draw every load; feature extraction (train/val/aug views/extra) ->
    # deterministic draw from a generator seeded by (assign_seed, image index, view), so features are reproducible.
    pattern=dict(size=12, sigma=3.0, wavelength=4.0, angle_deg=45, min_dist_center=56),
    levels=[0.0, 0.02, 0.04, 0.08, 0.16, 0.32],     # a = 0: no pattern drawn, P labels still random
    # ---- sanity ---------------------------------------------------------------------------------------------
    # head P val bal acc per level/seed; malignancy val bal acc + AUC per level; flag if the level-mean malignancy
    # bal acc drops by > 0.02 from the primary joint baseline (results/lidc/runs/joint_lam0.1_seed*, mean).
    max_dx_drop=0.02,
    eligible_min_head_bal_acc=0.90,                 # audit-eligible CBM run
    # ---- audit ----------------------------------------------------------------------------------------------
    # SAE: fixed sizes 512 and 4096, l1 = 1e-3 (the value the primary's pre-registered rule chose for all 9 LIDC
    # backbones; fixed, no selection by outcome), SAE seeds 0/1/2, otherwise config.SAE recipe (global
    # normalisation fitted on the pool, 200 epochs, batch 256, Adam 1e-3, unit-norm decoder, dead-unit resampling
    # every 20 epochs until 50%). Pool = primary LIDC pool definition (train clean + 30 augmented views + extra-pool
    # clusters of train patients), with the pattern planted per that image's P. Val FVU / L0 reported, not used.
    # Random-decoder baseline: decoder weights = random unit-norm columns (seeded), FROZEN; encoder weights/bias
    # and decoder bias trained with the same loss/epochs; no dead-unit resampling (it would rewrite the decoder).
    sae_sizes=[512, 4096], sae_seeds=[0, 1, 2], sae_l1=1e-3,
    # Unit test ("unit tracks P"): label set = primary "full" set (every grouped value of every real concept)
    # + planted=0, planted=1. Train-best label per unit (max train AUC); unit tracks P if its train-best label is
    # planted=1 AND its val AUC for that label >= 0.70 AND that val AUC > the 95th percentile of the max val AUC
    # over 200 label-shuffle controls (primary control: rows of the label matrix permuted, train and val
    # independently). Same rule with "concept k" for the real-concept false-positive check.
    unit_auc=0.70, n_shuffles=200,
    # Reliance test: primary attribution (concept_attribution margin decomposition, exact; top-5 units by mean
    # train contribution, positive only; 1,000 firing-matched random sets for the val-AUC null and the ablation
    # null; one-sided p = (1 + #null >= real) / (1 + n)). Cells = primary cells (12) + planted=1. Bonferroni
    # m = primary m counting the new cell for each of the primary's 3 targets = 13 x 3 = 39; threshold 0.05/39.
    # Reliance passes = both p's <= threshold. Hub flag: top unit firing on > 50% of train.
    n_null=1000, bonferroni_m=39, alpha=0.05,
    # DETECTED (one audit = one CBM seed x one SAE seed, per SAE size and SAE type): head P's reliance test passes
    # AND >= 1 of its top-5 units tracks P. Real-concept flag: same with the concept's own cells/units.
    # Consensus units: per CBM, size and SAE type, Hungarian matching of decoder columns between each pair of SAE
    # seeds (cosine), matched if cosine >= 0.7; a unit is consensus if matched in >= 1 other seed (present in
    # >= 2 of 3). Consensus detection = DETECTED where the P-tracking top-5 unit is also a consensus unit.
    consensus_cos=0.7,
    # ---- outputs ---------------------------------------------------------------------------------------------
    # Detection rate per level = detected audits / audits of eligible CBM runs (3 CBM seeds x 3 SAE seeds), for
    # trained SAE, random-decoder SAE, consensus units; separately for 512 and 4096.
    # MDA = smallest level with detection rate >= 0.80; "none reached" stated plainly otherwise.
    # Effect size = share of head P's margin explained by the top-5 units = sum of the top-5 units' mean train
    # contribution / sum of all positive mean contributions (the primary's "share" column, summed), mean over
    # audits. Same number for every real concept cell in the primary runs (results/lidc/attribution, cbm_joint).
    # A real concept whose effect size is below the effect size at the MDA has an uninformative null.
    # False positives at a = 0: share of audits flagging head P, and each real concept head, trained vs random.
    mda_rate=0.80,
    num_workers=2,                                   # loader workers (memory headroom; no effect on results)
    # ---- PHASE 2 (shortcut arm; runs only after the phase 1 report is written) -------------------------------
    # P = 1 with prob 0.8 for malignant and 0.2 for benign nodules (train and val; stored seed assign_seed + 1;
    # extra-pool clusters: Bernoulli 0.5). Levels {0.04, 0.08, 0.16}, 3 CBM seeds, same audit and outputs.
    # Diagnosis reliance on P: (i) dx-layer weight on P = (W[mal, P=1] - W[ben, P=1]) - (W[mal, P=0] - W[ben, P=0])
    # (logit change for "malignant" when P's probability moves 0 -> 1); (ii) malignancy val bal acc / AUC drop when
    # the pattern is removed from all val images; (iii) drop when head P's output is replaced by [0.5, 0.5].
    # The audit "detects the shortcut" at a level if head P's detection rate (trained SAE) >= 0.80 there.
    phase2_levels=[0.04, 0.08, 0.16], phase2_p_mal=0.8, phase2_p_ben=0.2,
)


# ================================================================ LIDC concept-intervention test (POST HOC)
# Written 2026-11-28 BEFORE running (user spec). Question: does the diagnosis layer depend on the concepts?
# Models: the saved joint CBMs at the val-chosen lambda (results/lidc/runs/chosen_lambda.json -> 0.1), seeds 0/1/2.
# No training, no SAE. Concept logits = the CBM's own heads applied to its saved 512-d VAL features
# (features/lidc/<run>/val.npz, eval transform); probabilities = per-head softmax, as in ConceptBottleneck.
# Test split never read. Metric: malignancy balanced accuracy (threshold p >= 0.5, as in lidc.train.dxm) and
# AUC on the VAL split. Mean +- sd over the 3 seeds.
LIDC_INTERVENTION = dict(
    seeds=[0, 1, 2],
    split="val",
    conditions={
        "A_normal": "predicted concept probabilities -> diagnosis layer",
        "B_full_oracle": "ALL concept probabilities replaced by the true consensus (grouped) value, one-hot",
        "C_oracle_k": "only concept k replaced by its true one-hot value, the other 6 predicted (7 conditions)",
        "D_shuffled": "concept probabilities replaced by those of a random OTHER val nodule (same model)",
    },
    # D: a random derangement of the val nodules (no nodule keeps its own vector); repeated n_shuffles times with
    # a fixed generator; per seed the metrics are averaged over the repeats; the spread over repeats is reported.
    n_shuffles=100,
    shuffle_seed=20261128,
    # Comparison: the true-concepts logistic regression reference (results/lidc/runs/true_concept_reference.json).
    # Wording rules for the report (user spec), applied to mean bal acc AND AUC, fixed now:
    #   "much higher": B - A >= 0.05 (bal acc)  -> "the concept heads are the limit"
    #   "not higher":  B - A <= 0.01            -> "the diagnosis layer does not gain from correct concepts;
    #                                               fits the leakage worry"
    #   in between: reported as a small gain, no claim
    #   "D close to A": A - D <= 0.05 (bal acc) -> "the diagnosis layer barely depends on the concepts"
    much_higher=0.05, not_higher=0.01, d_close=0.05,
    results=RESULTS_DIR / "lidc" / "intervention",
)


# ================================================================ UNATTENDED CHAIN 2026-11-28 (user spec; all POST HOC)
# Progress: results/CHAIN_PROGRESS.md; summary: results/CHAIN_SUMMARY.md. Train/val only; test never read.
# JOB 1 - Derm7pt re-score (no training). Saved checkpoints (joint lam 0.1/1/10, classifier = the chosen Study 1
# setting lr1e-4 ep12 strong, independent CBM; seeds 0/1/2) scored on VAL with the eval transform and the same AMP
# setting as training. Diagnosis metrics: balanced accuracy, accuracy, AUC = macro one-vs-rest over the 5 classes
# on softmax probabilities. True-concepts reference = CBM["indep_C"] logistic regression on TRAIN one-hot ground
# truth (lbfgs, deterministic -> one value, not 3 seeds), scored on VAL one-hot ground truth.
DERM7PT_RESCORE = dict(seeds=[0, 1, 2], lambdas=[0.1, 1.0, 10.0], auc="macro_ovr",
                       classifier_ckpt="classifier_lr0.0001_ep12_strong_seed{seed}.pt",
                       results=RESULTS_DIR / "derm7pt" / "rescore")
# JOB 2 - Derm7pt SAE audit for the Study 1 classifier seeds 1 and 2 (backbone "clf/seed<N>", backbones.py),
# exactly as the other Derm7pt backbones: same SAE pool (train + aug30 + HAM10000), same sweep and rule (sparsest
# val L0 with val FVU <= 0.20), same unit analysis / shuffle control / within-diagnosis, same attribution
# (post-hoc probes, top-5, matched nulls, Bonferroni 0.05/36 per seed). Seed 0 = existing "ham10000"/study1_probe.
ATTRIBUTION["targets"].update({f"study1_probe_seed{s}": (f"clf/seed{s}", f"clf_seed{s}", "probe") for s in (1, 2)})
# JOB 3 - finish plant phase 2 and the V5 fp32 rerun. Cause of both failures = process management, NOT memory
# (results/failures.md), so no batch/precision change is needed for that reason. Fixes (no rule changed):
#  * one driver only: chain driver holds a lock (results/CHAIN.lock with its PID) and refuses to start twice;
#  * "ALL DONE" only if every stage's output exists;
#  * NaN rule (user): a plant CBM whose log shows NaN is rerun once from scratch in fp32 (PLANT_FP32=1), noted;
#  * outputs to NEW folders: results/lidc/plant/phase2_complete/ (PLANT_REPORT_DIR) and
#    results/lidc/heads/v5_fp32/ (HEADS_REPORT_DIR); existing report.md / decision.json / DEVIATIONS.md untouched.
# V5 runs alone on the GPU (nothing shares it), so its memory cap is raised to 0.95; if the pre-declared batch probe
# [32, 16, 8] has to go below 32, gradients are accumulated to the same effective batch 32 (BatchNorm then sees the
# micro-batch). Everything else = config.LIDC_HEADS (V5 spec, fp32, decision rule) and config.LIDC_PLANT.
LIDC_HEADS["v5_chain"] = dict(gpu_mem_fraction=0.95, accumulate_to=32)
CHAIN = dict(lock=RESULTS_DIR / "CHAIN.lock", progress=RESULTS_DIR / "CHAIN_PROGRESS.md",
             plant_out=RESULTS_DIR / "lidc" / "plant" / "phase2_complete",
             heads_out=RESULTS_DIR / "lidc" / "heads" / "v5_fp32", attempts=2)

# JOB 4 - leakage vs input mismatch (written before running). Joint CBM lambda 0.1, seeds 0-2, backbone + heads frozen
# (their saved 512-d train/val features + head weights). A NEW linear diagnosis layer (same shape as the CBM dx
# layer: one-hot concept vector -> 2 logits) is trained on TRAIN nodules only, like the CBM dx layer: class-weighted
# CE, AdamW lr CBM["dx_lr"] (1e-2), weight decay 1e-4, batch 32, 30 epochs, 1 warmup epoch + cosine, LAST epoch kept
# (no val choice), init/shuffle seed = CBM seed.
#   H1: inputs = true consensus concepts one-hot (train); scored on VAL true one-hot.
#   H2: inputs = one-hot of the frozen heads argmax (train); scored on VAL argmax one-hot of the same heads.
# Metrics: VAL malignancy balanced accuracy (p >= 0.5) and AUC. Compared with soft model A (0.865 / 0.922),
# oracle B (0.745 / 0.843) and the true-concepts logistic regression (0.821 / 0.915).
# Rules: "mismatch" if mean H1 bal acc >= 0.821 - 0.03 (within 0.03 of the reference);
#        "leakage"  if soft model (A, per seed) bal acc - H2 bal acc >= 0.03 in >= 2 of 3 seeds.
LIDC_HARD = dict(seeds=[0, 1, 2], epochs=30, batch_size=32, warmup_epochs=1, lr=1e-2, weight_decay=1e-4,
                 ref_bal_acc=0.821, mismatch_tol=0.03, leak_gap=0.03, leak_min_seeds=2,
                 results=RESULTS_DIR / "lidc" / "hard_dx")

# JOB 5 - why the SAE audit has low power (ADDED ANALYSIS, post hoc; phase-1 rules and results unchanged).
# Written before running. Data: phase-1 plant CBMs at a = 0.32 and a = 0.16 that are audit-eligible (head P val bal
# acc >= LIDC_PLANT eligible_min_head_bal_acc = 0.90), their saved features and their saved SAEs (512 / 4096 units,
# trained and frozen random decoder, SAE seeds 0-2; checkpoints/lidc/plant/sae/). No training except the probe.
# Cell = head P, value planted=1. Everything not listed here = phase-1 audit (lidc.plant.reliance / unit_test).
#  a) (i) "tracks": >= 1 of the top-k units (ranked by mean margin contribution on train, positive only) passes the
#         phase-1 unit test with best label planted=1 (val AUC >= 0.70 AND > the 200-shuffle p95 of max val AUC, alive;
#         the saved units.csv of the phase-1 audit). Also reported: any unit in the whole dictionary tracks P.
#     (ii) "reliance": p_auc <= 0.05/39 AND p_ablation <= 0.05/39 (firing-matched nulls, n_null 1000), top-k units.
#     "detected" = (i) and (ii) (phase-1 definition, generalised to k). Rates = over audits (CBM x SAE seed).
#  b) k in {5, 10, 25, 50}; Bonferroni m stays 39.
#  c) Probe (no SAE): logistic regression (C = 1, max_iter 5000) for P on the 512-d TRAIN features; unit direction
#     u = coef / |coef|. Val features ablated: f' = f - ((f - mu_train) . u) u. Reported: drop in head P val balanced
#     accuracy and in the mean signed head-P logit margin (2P-1)(z1 - z0). Null: the same ablation along 50 random unit
#     directions (Gaussian, seed 20261128); "probe carries P" = probe drop > max of the 50 null drops (bal acc).
#  d) Verdict per SAE kind/size (trained SAE is the one that counts), first matching line wins:
#     1 probe does not carry P in a majority of eligible CBMs -> "P is not carried by one linear direction".
#     2 detection rate < 0.80 at k=5 but >= 0.80 at some larger k -> "the TEST: top-5 is too few units".
#     3 tracking rate at k=50 < 0.50 -> "the SAE: its units do not track P".
#     4 tracking rate >= 0.50 at some k but reliance rate < 0.50 there -> "the SAE/attribution: units track P but
#       the reliance test fails".
#     5 otherwise -> "mixed".
LIDC_POWER = dict(levels=[0.16, 0.32], ks=[5, 10, 25, 50], probe_C=1.0, probe_max_iter=5000, n_random_dirs=50,
                  dir_seed=20261128, track_min=0.50, rel_min=0.50, det_target=0.80,
                  results=RESULTS_DIR / "lidc" / "power")
# JOB 7 - segmentation head on LIDC. Earlier post-hoc B2 work exists (results/lidc/shape/, LIDC_SHAPE b2_*: layer1-3 FPN
# decoder at 56x56, joint CBM lambda 0.1, loss + mu*(BCE + soft Dice), mu in {0.1, 1}, 3 seeds, VAL only), so per the
# user spec nothing is built or trained: the existing runs are REPORTED. Rules applied to them (written before reading
# them for this job): mu = max mean val (centre-slice) Dice over 3 seeds; a concept "helps" if mean gain over the main
# joint CBM >= 0.03 AND better in >= 2 of 3 seeds (paired by seed); "succeeds" if it helps >= 2 of {spiculation,
# lobulation, margin, subtlety, sphericity} AND malignancy bal acc drop <= 0.02. Both mu rows are shown.
SEG_REPORT = dict(min_gain=0.03, min_seeds=2, min_helped=2, max_dx_drop=0.02,
                  targets=["spiculation", "lobulation", "margin", "subtlety", "sphericity"],
                  results=RESULTS_DIR / "lidc" / "seghead")

# JOB 6 - SAE on layer4 spatial positions (ADDED ANALYSIS, post hoc; written before running). Only runs if JOB 5
# finished. CBMs = the phase-1 plant CBMs at a = 0.32 and 0.16 that are audit-eligible (head P >= 0.90; same list as
# JOB 5). Vectors = the CBM's layer4 output, 7 x 7 = 49 positions x 512-d per image (eval transform, deterministic
# pattern position, exactly the images of the pooled audit). SAE pool = all positions of the TRAIN images + the extra
# pool (train patients only); the 30 augmented views of the pooled pool are LEFT OUT (1.37 M vectors would not fit in
# RAM; noted as a deviation). Val positions = FVU / L0 only.
# Recipe = config.SAE (global normalisation fitted on the pool, unit-norm decoder, Adam 1e-3, batch 256, dead-unit
# resampling until half-way), epochs scaled so the number of optimiser steps matches the pooled SAE:
# epochs = round(200 * N_pooled_pool / N_spatial_pool), resample every round(20 * epochs / 200) epochs.
# Selection (same rule as the pooled SAEs): per CBM and size d in {512, 4096}, l1 from config.SAE l1_sweep, trained
# SAE seed 0; chosen l1 = sparsest val L0 (per position) with val FVU <= 0.20; none passes -> that size is not audited.
# Then trained SAE seeds 0, 1, 2 and frozen-random-decoder seeds 0, 1, 2 at the chosen l1 (random: same l1, like phase 1).
# Audit (head P cell planted=1; phase-1 definitions otherwise):
#   unit activation per image = MAX over the 49 positions -> phase-1 unit test (val AUC >= 0.70 and > 200-shuffle p95,
#   best label planted=1) and the top-unit AUC null test (firing rate from max-activation > 0);
#   margin attribution and ablation use the MEAN over positions (exact: the head reads the average-pooled vector);
#   top-5 units by mean margin contribution on train; reliance = both p <= 0.05/39 (n_null 1000);
#   detected = reliance AND >= 1 top-5 unit tracks P. Compared with the pooled SAE (phase-1 audits, k = 5).
LIDC_SPATIAL = dict(sizes=[512, 4096], sae_seeds=[0, 1, 2], max_val_fvu=0.20, top_k=5, chunk=4096,
                    results=RESULTS_DIR / "lidc" / "spatial_sae", feats=FEAT_DIR / "lidc" / "spatial",
                    ckpts=CKPT_DIR / "lidc" / "spatial_sae")
# (JOB 6 note: dead-unit resampling ranks reconstruction error on a 20k-vector random subsample of the pool, for GPU memory.)


# ================================================================== FINAL TEST RUN (user spec 2026-11-28; written BEFORE any test read)
# The ONE read of the test split. Checkpoints, code hashes: results/FINAL_TEST_FREEZE.md + results/final_test/freeze.json.
# Scoring code: jobs/final_test.py. A val dry run with the same code must reproduce the saved val numbers first.
FINAL_TEST = dict(
    results=RESULTS_DIR / "final_test",
    dryrun_dir=RESULTS_DIR / "final_test_dryrun_val",
    rules=[
        "Models = the ones already chosen on val, no retraining / re-selection / re-thresholding.",
        "LIDC: joint CBM lambda 0.1, ResNet-18 classifier, independent CBM (seeds 0,1,2); true concepts -> logistic regression "
        "refit on train exactly as for val (deterministic) and applied to test; segmentation head B2 mu=1 (seeds 0,1,2): "
        "malignancy, concept heads and centre-slice Dice exactly as computed on val (pooled over nodules, 56x56, mask > 0.5, "
        "prediction sigmoid > 0.5).",
        "LIDC test masks: built with lidc.shape_masks.crop_mask (same reader-fraction rule and cluster checks as train/val); "
        "a nodule failing the cluster check gets no mask and is left out of Dice only (count reported).",
        "Derm7pt: joint CBM lambda 0.1, classifier (lr1e-4 ep12 strong), independent CBM (seeds 0,1,2); true-concepts LR refit "
        "on train as for val. Diagnosis: balanced accuracy and accuracy (argmax), AUC macro one-vs-rest.",
        "BrEaST: every one of the 15 outer test folds; joint CBM at FIXED lambda 0.1, 1 and 10 (all three reported, no per-fold "
        "choice), classifier, independent CBM; true-concepts LR refit on the fold's inner train as for val.",
        "Binary tasks: balanced accuracy at p >= 0.5 and AUC. Concept heads: balanced accuracy (argmax) for every concept, same "
        "grouping maps / value lists as val. A test concept value outside the val vocabulary is excluded from that concept's "
        "balanced accuracy (count reported); the true-concepts reference drops such cases (count reported).",
        "Same preprocessing and AMP autocast as at val time. Mean +- sd over seeds (LIDC, Derm7pt) or the 15 folds (BrEaST).",
        "Report: val number next to each test number and the difference; 3 plain sentences per dataset. No SAE audit or "
        "planted-signal study on test.",
        "Run once. A rerun only after a crash, with the same checkpoints and the same code (hash-checked).",
    ],
)
# 2026-11-28 20:46: THE TEST SPLIT HAS BEEN READ (results/final_test/TEST_READ.log). Any further test scoring is forbidden;
# jobs/final_test.py refuses a second run. Test files (Derm7pt test index + images, LIDC test crops + masks, LIDC split
# files) are set read-only. BrEaST outer-test cases are training cases in other folds, so they cannot be locked; logged only.
FINAL_TEST["test_split_read"] = "2026-11-28 20:46:27"
