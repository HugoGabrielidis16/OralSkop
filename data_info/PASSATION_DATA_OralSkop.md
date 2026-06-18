# OralSkop — Fiche de passation : Pipeline de données (étape 03)

**Destinataires :** équipe modèle (entraînement, augmentation, évaluation)
**Auteur du pipeline data :** Hamid
**Livrable principal :** `manifest_03_master_FINAL.csv`
**Statut :** données curées, dédupliquées, splittées — **entraînables immédiatement**

---

## 1. TL;DR — ce que vous devez savoir en 30 secondes

- **Un seul fichier source de vérité :** `manifest_03_master_FINAL.csv` (≈ 104 042 lignes = 1 ligne par image unique).
- **Les images physiques restent dans `02_PROCESSED/`** (read-only). Le CSV pointe vers elles via `image_path` (chemin relatif à `02_PROCESSED/`).
- **Le split est déjà fait** : colonne `split` ∈ {`train`, `valid`, `test`, `pretrain`}.
- **C'est du multi-label** : une image peut avoir plusieurs classes (`carie|maladie_parodontale`), séparées par `|`.
- **Deux niveaux de label** : `canonical_coarse` (≈14 classes, robuste) et `canonical_fine` (≈33 classes, détaillé).
- Vous chargez l'image depuis `02_PROCESSED/ + image_path`, vous lisez son label, vous appliquez vos transforms (resize/normalisation/augmentation) **côté DataLoader**. Le pipeline data ne fait PAS le resize/augmentation (c'est votre part, ça dépend du modèle choisi).

---

## 2. Le fichier CSV — schéma des colonnes

| Colonne | Description | Exemple |
|---|---|---|
| `dataset` | dataset source de l'image | `sitol2_oral_14k` |
| `image_path` | chemin de l'image, **relatif à `02_PROCESSED/`** | `MULTI/sitol2_oral_14k/.../img.jpg` |
| `label_path` | chemin de l'annotation native (txt YOLO, masque .png…) ou `(folder-class)` si la classe vient du dossier | `GINGIVITE/.../labels/img.txt` |
| `annotation_format` | format natif de l'annotation (voir §5) | `yolo-bbox`, `classif`, `segmentation-mask`… |
| `split` | partition | `train` / `valid` / `test` / `pretrain` |
| `labels_bruts` | label(s) brut(s) d'origine, avant harmonisation | `DentalCaries`, `0|1` |
| `canonical_fine` | classe(s) fine harmonisée(s), séparées par `\|` | `caries_moderee` |
| `canonical_coarse` | classe(s) grossière(s) harmonisée(s), séparées par `\|` | `carie` |
| `extra_note` | métadonnées : valeurs de pixels (masques), traces de fusion dédup, flags | `pixel_values=1\|4; ... DEDUP:fusion_3copies` |
| `patient_id` | identifiant patient (anti-fuite) ; `img::...` = patient unique anonyme | `SMITA10360` ou `img::CARIES/...` |

**Reconstruction du chemin absolu d'une image :**
`<racine>/02_PROCESSED/ + image_path`
(sur la VM : `~/oralskop/data/02_PROCESSED/`)

---

## 3. Volumétrie

- **Total : 104 042 images uniques** (issues de 27 datasets, après déduplication).
- **Labellisées (entraînement supervisé) : ≈ 55 700**
  - `train` : 44 551
  - `valid` : 5 529
  - `test` : 5 621
  - (ratio ≈ **80 / 10 / 10**)
- **Non labellisées (`pretrain`) : 48 341** (MetaDent — voir §6).

---

## 4. Ontologie des labels (2 niveaux)

Le label de chaque image a été harmonisé via une ontologie clinique à deux niveaux. **Stratégie : entraîner sur `canonical_coarse` pour la robustesse, utiliser `canonical_fine` pour les têtes spécialisées ou l'analyse.**

### Classes COARSE (≈14) → distribution (train+valid+test)

| Coarse | ~Total | Remarque |
|---|---|---|
| `sain` | 19 711 | classe négative (gencive/muqueuse/dent saine) |
| `carie` | 12 563 | toutes sévérités + dents temporaires/permanentes |
| `lesion_muqueuse_benigne` | 4 842 | ulcères, aphtes, herpès, candidose… |
| `anatomie` | 4 618 | "dent"/"bouche" — classe de contexte peu informative |
| `maladie_parodontale` | 3 771 | gingivite + parodontite + MGI gradée |
| `anomalie_de_couleur` | 2 332 | décoloration, coloration externe |
| `lesion_muqueuse_suspecte` | 2 126 | **RED FLAG : OPMD + cancer oral (escalade)** |
| `depots_dentaires` | 1 744 | tartre, plaque |
| `anomalie_dentaire` | 1 569 | hypodontie |
| `signe_fonctionnel` | 546 | langue marquée |
| `ortho_structure` | 305 | malocclusion, espacement |
| `pathologie_urgente` | 210 | **RED FLAG : abcès, fracture** |
| `restauration` | 14 | **micro-classe → train-only (voir §7)** |
| `usure_dentaire` | 2 | **micro-classe → train-only (voir §7)** |

### Classes FINE principales
`muqueuse_saine`, `caries_moderee`, `caries_cavitaire`, `caries_initiale`, `caries_dent_temporaire`, `caries_dent_permanente`, `gingivite`, `parodontite`, `gingivite_gradee_MGI`, `ulcere`, `aphte`, `herpes`, `candidose`, `gingivostomatite`, `tumeur_benigne_ou_kyste`, `opmd`, `cancer_oral`, `tartre`, `plaque`, `decoloration`, `coloration_externe`, `hypodontie`, `dent_saine`, `gencive_saine`, `sain_generique`, `langue_normale`, `langue_marquee`, `dent_objet`, `bouche`, `malocclusion`, `espacement`, `abces`, `fracture_fissure`.

> La table de correspondance complète `label_brut → fine → coarse` est dans `ontology_mapping.csv` (le « dictionnaire » du projet).

---

## 5. Formats d'annotation présents (colonne `annotation_format`)

Le dataset est **polyvalent** : on a conservé le type d'annotation natif de chaque source plutôt que de tout convertir (la conversion se fait à l'entraînement, selon le modèle). Vous trouverez :

| Format | Signification | Comment l'utiliser |
|---|---|---|
| `classif` | classe au niveau image (label = `canonical_*`) | classification simple |
| `yolo-bbox` | bounding boxes ; `label_path` = fichier `.txt` YOLO (class_id cx cy w h, normalisé) | détection, ou dériver un label image |
| `segmentation-mask` | masque PNG ; `label_path` = masque ; `extra_note` contient `pixel_values=...` | segmentation pixel-level (voir §6) |
| `captioning` | annotation textuelle par-dent (MGI) | gingivite gradée |
| `unlabeled-pretraining` | **pas de label** (MetaDent) | pré-entraînement auto-supervisé |
| combinaisons (`classif\|yolo-bbox`…) | image fusionnée portant **plusieurs** annotations natives (issue de la dédup) | choisir selon votre tâche |

---

## 6. Cas particuliers à connaître (IMPORTANT)

### 6.1 — MetaDent = corpus de pré-entraînement, PAS de labels
- 48 341 images dentaires réelles **sans diagnostic** (`split=pretrain`, `annotation_format=unlabeled-pretraining`, `canonical_*=image_contexte_non_labellisee`).
- Vérifié factuellement : le dataset publié ne fournit aucun label pathologique exploitable (le benchmark officiel ne couvre que 71 images).
- **Usage recommandé :** pré-entraînement auto-supervisé (SimCLR/DINO/MAE…) du backbone, **avant** le fine-tuning supervisé sur les données labellisées. Ne JAMAIS les inclure dans train/valid/test supervisé.

### 6.2 — oral_mamba = masques de segmentation multi-classes par pixel
- Les masques encodent la classe **par valeur de pixel** (pas par image). `extra_note` liste les `pixel_values` réellement présents dans chaque masque.
- Légende des valeurs : **`1` = gingivite (certain)**, **`4` = caries (présumé)**, **`2` et `3` = non documentés** (la doc source ne les définit pas — NE PAS deviner ; à clarifier visuellement si votre tâche de segmentation en a besoin).
- Pour ces lignes, `canonical_fine`/`coarse` sont **vides** : en segmentation, le label est au niveau pixel, pas image. Lisez le masque.

### 6.3 — mithi = caries en deux classes
- `0` = **carie sur dent temporaire** (lait), `1` = **carie sur dent permanente** (source : papier Nature, Ahmed et al. 2025). Les deux → coarse `carie`.
- Seul le sous-ensemble « Benchmarking » avec labels YOLO a été conservé (les formats COCO/VOC/LabelMe et le doublon `Dataset/` ont été écartés).

### 6.4 — Multi-label & co-pathologies
- ~2 051 images portent **légitimement** plusieurs classes (ex `depots_dentaires|maladie_parodontale` = tartre + gingivite coexistants). C'est une **richesse** (réalité clinique), pas un bug. Gérez-le en multi-label (sigmoïde + BCE) ou choisissez la classe dominante selon votre tâche.

---

## 7. Pièges & règles de curation déjà appliquées

> Tout ceci est **déjà fait** dans le CSV. C'est listé pour que vous compreniez la base et ne refassiez pas le travail.

### 7.1 — Micro-classes ultra-rares → `train` uniquement
`usure_dentaire` (2 images) et `restauration` (14 images) sont **trop rares** pour être apprises/évaluées. Elles sont forcées en `train` (absentes de valid/test) et **ne doivent pas être traitées comme des classes cibles à prédire** — au mieux, exemples négatifs/« autre ». Ne calculez pas de métrique dessus.

### 7.2 — Anti-fuite de données (data leakage) — DÉJÀ TRAITÉ
Trois protections appliquées :
1. **Purge des augmentations pré-appliquées** : les images déjà augmentées par les datasets sources (sajid, chandrashekar, exports Roboflow) ont été retirées (≈10 600 images). **Ne réintroduisez pas d'augmentation figée — augmentez à la volée dans le DataLoader.**
2. **Déduplication visuelle (pHash)** : 26 260 doublons visuels **inter-datasets** détectés (≈32 % de la base !) et fusionnés (1 image unique héritant de tous les labels de ses copies). Sans ça, la même photo se serait retrouvée en train ET en test → score gonflé.
3. **Split patient-aware** : pour CODE et smart_om (1 008 patients, ~16 photos/patient via l'ID `SMITA…`), **toutes les vues d'un même patient sont dans le même split**. Crucial car ces datasets portent les classes red-flag (OPMD/cancer).

### 7.3 — Contradictions d'annotation retirées
1 096 images dont les datasets sources se contredisaient (« pathologie » vs « sain » sur la **même** image) ont été supprimées (log : `dedup_supprimes_patho_sain.csv`). Évite d'injecter des faux négatifs, surtout sur les classes red-flag.

### 7.4 — Déséquilibre des classes (à gérer côté entraînement)
La base est fortement déséquilibrée (`sain` ≈ 20k vs `pathologie_urgente` ≈ 210). **À votre charge :** pondération de la loss (class weights), oversampling des classes rares, ou focal loss. Les comptes par classe et par split sont dans §4.

---

## 8. Ce qui RESTE à votre charge (équipe modèle)

Le pipeline data s'arrête volontairement avant ces étapes, car elles dépendent du modèle choisi :

1. **Redimensionnement & normalisation** des images (ex 224×224 + normalisation ImageNet pour ConvNeXt ; 640×640 pour YOLO).
2. **Augmentation à la volée** dans le DataLoader (flip horizontal, rotation légère, color jitter, etc.). ⚠️ Pas d'augmentation figée sur disque (cf §7.2).
3. **Conversion des annotations** vers le format exact de votre modèle (masques → tenseurs de classes ; bbox → cibles de détection ; multi-label → vecteurs sigmoïde).
4. **Gestion du déséquilibre** (class weights / sampling / focal loss).
5. **Stratégie pretrain → finetune** si vous exploitez les 48k MetaDent.

---

## 9. Exemple minimal de chargement (PyTorch)

```python
import csv, os
from PIL import Image
from torch.utils.data import Dataset

ROOT = "chemin/vers/02_PROCESSED"   # adapter
MANIFEST = "manifest_03_master_FINAL.csv"

class OralSkopDataset(Dataset):
    def __init__(self, split, transform=None, level="coarse"):
        self.rows = []
        with open(MANIFEST, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if r["split"] != split:
                    continue
                # exclure le non-labellise pour l'entrainement supervise
                if r["annotation_format"] == "unlabeled-pretraining":
                    continue
                labels = r[f"canonical_{level}"].split("|")
                labels = [l for l in labels if l]   # multi-label
                if not labels:
                    continue                         # masques pixel-level: gerer a part
                self.rows.append((r["image_path"], labels))
        self.transform = transform

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        rel, labels = self.rows[i]
        img = Image.open(os.path.join(ROOT, rel)).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, labels   # encoder labels en multi-hot selon votre vocabulaire
```

> Pour la **segmentation** (oral_mamba), filtrez `annotation_format == "segmentation-mask"` et chargez `label_path` (le masque) + lisez `pixel_values` dans `extra_note`.
> Pour la **détection** (YOLO), filtrez `annotation_format` contenant `yolo-bbox` et parsez `label_path` (.txt).

---

## 10. Fichiers d'audit (traçabilité, pour le jury et la reproductibilité)

| Fichier | Contenu |
|---|---|
| `manifest_03_master_FINAL.csv` | **le livrable** (manifeste final splitté) |
| `ontology_mapping.csv` | dictionnaire `label_brut → fine → coarse` (101+ entrées) |
| `phash_values.csv` | empreintes pHash de chaque image (rejouer la dédup sans recalcul) |
| `dedup_flags_divergents.csv` | groupes de doublons aux labels divergents (inspectés) |
| `dedup_supprimes_patho_sain.csv` | log des images supprimées (contradiction patho/sain) |

---

## 11. Récapitulatif du pipeline (de la donnée brute au manifeste)

```
01_RAW (zips, coffre, jamais modifié)
   │  extraction
   ▼
02_PROCESSED (images extraites, read-only)
   │  + ontology_mapping.csv (harmonisation des labels)
   │  scanners par format (YOLO / classif / masques / VIA / mithi / MGI / MetaDent)
   │     → appariement image↔annotation SANS mismatch
   │     → purge des augmentations pré-appliquées (anti-fuite)
   ▼
manifest_03_master.csv (130 582 lignes, 7 groupes unifiés)
   │  dédup pHash (−26 260 doublons visuels, fusion des labels)
   │  règle clinique (−1 096 contradictions patho/sain)
   ▼
manifest_03_master_dedup.csv (104 042 images uniques)
   │  + patient_id (anti-fuite intra-dataset CODE/smart_om)
   │  split stratifié 80/10/10, patient-aware, multi-niveau
   ▼
manifest_03_master_FINAL.csv  ←  VOUS ÊTES ICI ✅
```

---

*Données curées avec une rigueur de niveau publication : déduplication visuelle inter-datasets, split patient-aware, suppression des contradictions, traçabilité complète. Toute question sur une décision de curation → demander à Hamid.*
