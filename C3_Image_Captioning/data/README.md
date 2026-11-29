# Task C3: Flickr8k Image Captioning Dataset

## Dataset Overview
- **Name:** Flickr8k
- **Source:** Kaggle (`adityajn105/flickr8k`) / University of Illinois at Urbana-Champaign (UIUC)
- **URL:** https://www.kaggle.com/datasets/adityajn105/flickr8k
- **Total Images:** 8,091 images in JPEG format.
- **Captions:** Exactly 5 reference captions per image (40,455 captions total).
- **Official Splits (Split by Image):**
  - **Train Split:** 6,000 images (30,000 captions)
  - **Validation (Dev) Split:** 1,000 images (5,000 captions)
  - **Test Split:** 1,091 images (5,455 captions)

## Dataset Structure
- `Flickr8k.token.txt`: Mapping of `<image_id>#<caption_index>` to human-annotated reference captions.
- `Flickr_8k.trainImages.txt`: List of 6,000 image filenames for training.
- `Flickr_8k.devImages.txt`: List of 1,000 image filenames for validation.
- `Flickr_8k.testImages.txt`: List of 1,000 image filenames for testing.
- `Images/`: Directory containing 8,091 JPEG images (~1 GB).

## How to Download
To download the images and annotations via Kaggle CLI:

```bash
kaggle datasets download -d adityajn105/flickr8k --unzip -p C3_Image_Captioning/data/
```

Or download directly from [Kaggle Flickr8k](https://www.kaggle.com/datasets/adityajn105/flickr8k).
