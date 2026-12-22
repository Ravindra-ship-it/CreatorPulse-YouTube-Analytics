import pandas as pd
import numpy as np

# 1. Load raw dataset (youtube.csv) with encoding fallback
df = pd.read_csv('../data/youtube.csv', encoding='utf-8', encoding_errors='replace')

# 2. Remove duplicate video entries & missing core fields
df.drop_duplicates(subset=['video_id'], keep='last', inplace=True)
df.dropna(subset=['title', 'channel_title', 'views'], inplace=True)

# 3. Date parsing & month extraction
df['publish_date'] = pd.to_datetime(df['publish_date'], dayfirst=True, errors='coerce')
df['publish_month'] = df['publish_date'].dt.month_name()

# 4. Feature Engineering (Custom Engagement Metrics)
df['engagement_rate'] = np.where(
    df['views'] > 0, ((df['likes'] + df['comment_count']) / df['views']) * 100, 0
).round(2)

df['like_ratio'] = np.where(
    df['views'] > 0, (df['likes'] / df['views']) * 100, 0
).round(2)

df['dislike_ratio'] = np.where(
    df['likes'] > 0, (df['dislikes'] / df['likes']) * 100, 0
).round(2)

df['title_length'] = df['title'].astype(str).apply(len)
df['tag_count'] = df['tags'].apply(
    lambda x: 0 if str(x) == '[none]' else len(str(x).split('|'))
)

# --- NAYE COLUMNS (Page 2 & 3 ke liye) ---
category_map = {
    1: 'Film & Animation', 2: 'Autos & Vehicles', 10: 'Music',
    15: 'Pets & Animals', 17: 'Sports', 19: 'Travel & Events',
    20: 'Gaming', 22: 'People & Blogs', 23: 'Comedy',
    24: 'Entertainment', 25: 'News & Politics', 26: 'Howto & Style',
    27: 'Education', 28: 'Science & Tech', 29: 'Nonprofits & Activism'
}
df['category_name'] = df['category_id'].map(category_map).fillna('Other')

def tag_bucket(count):
    if count == 0:
        return 'No Tags'
    elif count <= 5:
        return '1–5 Tags'
    elif count <= 15:
        return '6–15 Tags'
    else:
        return '15+ Tags'

df['tag_bucket'] = df['tag_count'].apply(tag_bucket)

# 5. Export curated columns for Power BI
cols = [
    'video_id', 'title', 'channel_title', 'category_id', 'category_name',
    'publish_country', 'publish_date', 'publish_month', 'published_day_of_week',
    'time_frame', 'views', 'likes', 'dislikes', 'comment_count',
    'engagement_rate', 'like_ratio', 'dislike_ratio', 'title_length',
    'tag_count', 'tag_bucket', 'comments_disabled', 'ratings_disabled'
]
cleaned_df = df[cols]
cleaned_df.to_csv('../data/cleaned_youtube_data.csv', index=False)
print('Data cleaning complete! Total unique videos saved:', len(cleaned_df))
