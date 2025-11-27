import pandas as pd
import numpy as np
from dotenv import load_dotenv
import plotly.graph_objects as go

from langchain_community.document_loaders import TextLoader

from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import CharacterTextSplitter
from langchain_chroma import Chroma

import gradio as gr

load_dotenv()

books = pd.read_csv('books_with_emotions.csv')

books_cleaned = pd.read_csv('books_cleaned.csv')
print("Cleaned columns:", books_cleaned.columns.tolist())  # Debug print

books["large_thumbnail"] = books["thumbnail"] + "&fife=w800"
books["large_thumbnail"] = np.where(
    books["large_thumbnail"].isna(),
    "cover-not-found.jpeg",
    books["large_thumbnail"],
)

raw_documents = TextLoader("tagged_description.txt", encoding="utf8").load()

#raw_documents = TextLoader("BookRecommender-main/nlp/tagged_description.txt", encoding="utf8").load()
text_splitter = CharacterTextSplitter(chunk_size=0, chunk_overlap=0, separator="\n")
documents = text_splitter.split_documents(raw_documents)
db_books = Chroma.from_documents(documents, OpenAIEmbeddings())

def create_emotion_pie_chart(emotions):
    fig = go.Figure(data=[go.Pie(
        labels=list(emotions.keys()),
        values=list(emotions.values()),
        hole=.3,
        marker_colors=['#FFD700', '#4169E1', '#FF4500', '#800000', '#FF69B4']
    )])
    fig.update_layout(
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font=dict(color='white')
    )
    return fig

def get_book_details(isbn13):
    book = books[books["isbn13"] == isbn13].iloc[0]
    book_cleaned = books_cleaned[books_cleaned["isbn13"] == isbn13].iloc[0]
    print("Cleaned book data:", book_cleaned.to_dict())  # Debug print
    
    emotions = {
        "joy": float(book.get("joy", 0)),
        "sadness": float(book.get("sadness", 0)),
        "anger": float(book.get("anger", 0)),
        "fear": float(book.get("fear", 0)),
        "surprise": float(book.get("surprise", 0))
    }
    
    return {
        "title": book.get("title", "Title not available"),
        "authors": book.get("authors", "Author not available"),
        "description": book.get("description", "Description not available"),
        "categories": book.get("categories", "Categories not available"),
        "published_date": book_cleaned["published_year"],
        "publisher": "Publisher information not available",
        "page_count": book_cleaned["num_pages"],
        "language": "Language information not available",
        "thumbnail": book.get("large_thumbnail", "cover-not-found.jpeg"),
        "emotions": emotions,
        "emotion_chart": create_emotion_pie_chart(emotions)
    }

def retrieve_semantic_recommendations(
        query: str,
        category: str = None,
        tone: str = None,
        initial_top_k: int = 50,
        final_top_k: int = 16,
) -> pd.DataFrame:
    recs = db_books.similarity_search(query, k=initial_top_k)
    books_list = [int(rec.page_content.strip('"').split()[0]) for rec in recs]
    book_recs = books[books["isbn13"].isin(books_list)].head(initial_top_k)

    if category != "All":
        book_recs = book_recs[book_recs["simple_categories"] == category].head(final_top_k)
    else:
        book_recs = book_recs.head(final_top_k)

    if tone == "Happy":
        book_recs.sort_values(by="joy", ascending=False, inplace=True)
    elif tone == "Surprising":
        book_recs.sort_values(by="surprise", ascending=False, inplace=True)
    elif tone == "Angry":
        book_recs.sort_values(by="anger", ascending=False, inplace=True)
    elif tone == "Suspenseful":
        book_recs.sort_values(by="fear", ascending=False, inplace=True)
    elif tone == "Sad":
        book_recs.sort_values(by="sadness", ascending=False, inplace=True)
        print("Top 10 after sadness sort:")
        print(book_recs[["title", "sadness"]].head(10))

    return book_recs

def recommend_books(
        query: str,
        category: str,
        tone: str
):
    recommendations = retrieve_semantic_recommendations(query, category, tone)
    results = []

    for _, row in recommendations.iterrows():
        description = row["description"]
        truncated_desc_split = description.split()
        truncated_description = " ".join(truncated_desc_split[:30]) + "..."

        authors_split = row["authors"].split(";")
        if len(authors_split) == 2:
            authors_str = f"{authors_split[0]} and {authors_split[1]}"
        elif len(authors_split) > 2:
            authors_str = f"{', '.join(authors_split[:-1])}, and {authors_split[-1]}"
        else:
            authors_str = row["authors"]

        caption = f"{row['title']} by {authors_str}: {truncated_description}"
        results.append((row["large_thumbnail"], caption))
    return results

categories = ["All"] + sorted(books["simple_categories"].unique())
tones = ["All"] + ["Happy", "Surprising", "Angry", "Suspenseful", "Sad"]

with gr.Blocks(theme=gr.themes.Glass(
    primary_hue="red",
    secondary_hue="red",
    neutral_hue="red",
    radius_size="md",
    text_size="md",
    font=["Söhne", "ui-sans-serif", "system-ui", "sans-serif"]
)) as dashboard:
    gr.Markdown("# Semantic book recommender", elem_classes="dark-red-bg")

    with gr.Row():
        user_query = gr.Textbox(label="Please enter a description of a book:",
                              placeholder="e.g., A story about forgiveness")
        category_dropdown = gr.Dropdown(choices=categories, label="Select a category:", value="All")
        tone_dropdown = gr.Dropdown(choices=tones, label="Select an emotional tone:", value="All")
        submit_button = gr.Button("Find recommendations")

    gr.Markdown("## Recommendations")
    gallery = gr.Gallery(label="Recommended books", columns=8, rows=2)
    
    # Book details components
    with gr.Accordion("Book Details", open=False) as book_details:
        with gr.Row():
            with gr.Column(scale=1):
                book_image = gr.Image(label="Cover")
            with gr.Column(scale=2):
                book_title = gr.Markdown("# Title")
                book_authors = gr.Markdown("## Authors")
                book_description = gr.Markdown("### Description")
                with gr.Row():
                    book_publisher = gr.Markdown("**Publisher:** ")
                    book_published = gr.Markdown("**Published:** ")
                with gr.Row():
                    book_pages = gr.Markdown("**Pages:** ")
                    book_language = gr.Markdown("**Language:** ")
                book_categories = gr.Markdown("**Categories:** ")
                
                gr.Markdown("### Emotional Analysis")
                emotion_chart = gr.Plot()

    def show_book_details(evt: gr.SelectData):
        # Get the selected book's index
        idx = evt.index
        # Get the book's ISBN from the recommendations DataFrame
        isbn13 = recommendations.iloc[idx]["isbn13"]
        book = get_book_details(isbn13)
        
        return {
            book_image: book["thumbnail"],
            book_title: f"# {book['title']}",
            book_authors: f"## By {book['authors']}",
            book_description: f"### Description\n{book['description']}",
            book_publisher: f"**Publisher:** {book['publisher']}",
            book_published: f"**Published:** {book['published_date']}",
            book_pages: f"**Pages:** {book['page_count']}",
            book_language: f"**Language:** {book['language']}",
            book_categories: f"**Categories:** {book['categories']}",
            emotion_chart: book["emotion_chart"]
        }

    def recommend_and_store(query, category, tone):
        global recommendations
        recommendations = retrieve_semantic_recommendations(query, category, tone)
        return recommend_books(query, category, tone)

    submit_button.click(
        fn=recommend_and_store,
        inputs=[user_query, category_dropdown, tone_dropdown],
        outputs=gallery
    )
    
    gallery.select(
        fn=show_book_details,
        outputs=[
            book_image, book_title, book_authors, book_description,
            book_publisher, book_published, book_pages, book_language,
            book_categories, emotion_chart
        ]
    )

    # Add custom CSS for dark red background
    gr.HTML("""
    <style>
        :root {
            --primary-color: rgb(30, 0, 0) !important;
            --secondary-color: rgb(30, 0, 0) !important;
            --neutral-color: rgb(30, 0, 0) !important;
        }
        .dark-red-bg {
            background-color: rgb(30, 0, 0) !important;
            color: white !important;
            font-size: 5.5em !important;
            font-weight: 900 !important;
            text-align: center !important;
            padding: 30px !important;
            text-transform: uppercase !important;
            letter-spacing: 2px !important;
            text-shadow: 2px 2px 4px rgba(0, 0, 0, 0.5) !important;
        }
        .gradio-container {
            background-color: rgb(30, 0, 0) !important;
        }
        .gradio-interface {
            background-color: rgb(30, 0, 0) !important;
        }
        .gradio-block {
            background-color: rgb(30, 0, 0) !important;
        }
        .gradio-box {
            background-color: rgb(30, 0, 0) !important;
        }
        .gradio-input, .gradio-output {
            background-color: rgb(30, 0, 0) !important;
        }
        .gradio-button {
            background-color: rgb(30, 0, 0) !important;
            border: 1px solid white !important;
        }
        .gradio-button:hover {
            background-color: rgb(40, 0, 0) !important;
        }
        .gradio-dropdown, .gradio-textbox {
            background-color: rgb(30, 0, 0) !important;
            border: 1px solid white !important;
        }
        .gradio-accordion {
            background-color: rgb(30, 0, 0) !important;
            border: 1px solid white !important;
        }
        .gradio-gallery {
            background-color: rgb(30, 0, 0) !important;
        }
        .gradio-markdown {
            color: white !important;
        }
        .gradio-label {
            color: white !important;
        }
        .gradio-accordion-header {
            background-color: rgb(30, 0, 0) !important;
        }
        .gradio-accordion-content {
            background-color: rgb(30, 0, 0) !important;
        }
        .gradio-tab-nav {
            background-color: rgb(30, 0, 0) !important;
        }
        .gradio-tab-nav button {
            background-color: rgb(30, 0, 0) !important;
            color: white !important;
        }
        .gradio-tab-nav button.selected {
            background-color: rgb(40, 0, 0) !important;
        }
        .gradio-tab-nav button:hover {
            background-color: rgb(40, 0, 0) !important;
        }
        .gradio-panel {
            background-color: rgb(30, 0, 0) !important;
        }
        .gradio-group {
            background-color: rgb(30, 0, 0) !important;
        }
        .gradio-row {
            background-color: rgb(30, 0, 0) !important;
        }
        .gradio-column {
            background-color: rgb(30, 0, 0) !important;
        }
        .gradio-form {
            background-color: rgb(30, 0, 0) !important;
        }
        .gradio-form-item {
            background-color: rgb(30, 0, 0) !important;
        }
        .gradio-form-item-label {
            color: white !important;
        }
        .gradio-form-item-input {
            background-color: rgb(30, 0, 0) !important;
        }
        .gradio-form-item-input input, 
        .gradio-form-item-input select, 
        .gradio-form-item-input textarea {
            background-color: rgb(30, 0, 0) !important;
            color: white !important;
            border: 1px solid white !important;
        }
    </style>
    """)

if __name__ == "__main__":
    dashboard.launch()