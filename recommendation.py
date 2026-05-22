import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# 1. Create a mock dataset of movies and their genres
def create_movie_dataset():
    movies_data = {
        'movie_id': [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
        'title': [
            'The Dark Knight', 
            'Inception', 
            'Interstellar', 
            'The Hangover', 
            'Superbad', 
            'The Conjuring', 
            'Insidious', 
            'Toy Story', 
            'Finding Nemo',
            'Avatar'
        ],
        'genres': [
            'Action Dark Knight Thriller Sci-Fi',
            'Action Sci-Fi Thriller Heist',
            'Sci-Fi Adventure Drama Space',
            'Comedy Rowdy Wild Hilarious',
            'Comedy Teen HighSchool Awkward',
            'Horror Supernatural Scary Thriller',
            'Horror Ghosts Haunted Suspense',
            'Animation Kids Comedy Adventure',
            'Animation Kids Adventure Family',
            'Action Sci-Fi Adventure Fantasy'
        ]
    }
    return pd.DataFrame(movies_data)

# 2. Recommendation Engine Function
def get_recommendations(movie_title, df, top_n=3):
    # Convert titles to lowercase for foolproof matching
    df['title_lower'] = df['title'].str.lower()
    movie_title_lower = movie_title.lower()
    
    # Check if the requested movie exists in our database
    if movie_title_lower not in df['title_lower'].values:
        return f"Error: '{movie_title}' was not found in the database. Please try another movie."
    
    # Initialize CountVectorizer to convert genre text strings into token count vectors
    cv = CountVectorizer()
    count_matrix = cv.fit_transform(df['genres'])
    
    # Calculate the Cosine Similarity Matrix across all vectors
    similarity_matrix = cosine_similarity(count_matrix)
    
    # Get the index of the movie that matches the user's input
    movie_idx = df[df['title_lower'] == movie_title_lower].index[0]
    
    # Get pairwise similarity scores of all movies with that movie
    # Enumerate helps keep track of the original index positions: (index, score)
    similarity_scores = list(enumerate(similarity_matrix[movie_idx]))
    
    # Sort the movies based on similarity scores in descending order
    sorted_scores = sorted(similarity_scores, key=lambda x: x[1], reverse=True)
    
    # Exclude the first item because it's the target movie itself (similarity is 1.0)
    # Grab the top_n results requested
    recommended_indices = [item[0] for item in sorted_scores[1:top_n+1]]
    
    # Return the matching titles from the dataframe
    return df['title'].iloc[recommended_indices].tolist()


# 3. Main interactive execution block
if __name__ == "__main__":
    # Initialize the data frame
    movie_df = create_movie_dataset()
    
    print("==================================================")
    print("         CONTENT-BASED MOVIE RECOMMENDATION       ")
    print("==================================================")
    print("Available movies in database:")
    for t in movie_df['title']:
        print(f" - {t}")
    print("==================================================")
    
    while True:
        try:
            user_input = input("\nEnter a movie you like (or type 'exit' to quit): ").strip()
            
            if user_input.lower() in ['exit', 'quit', 'bye']:
                print("Thank you for using the recommendation system!")
                break
                
            if not user_input:
                continue
                
            recommendations = get_recommendations(user_input, movie_df, top_n=3)
            
            if isinstance(recommendations, list):
                print(f"\nBecause you liked '{user_input}', you might also enjoy:")
                for idx, movie in enumerate(recommendations, 1):
                    print(f" {idx}. {movie}")
            else:
                print(recommendations)  # Prints the error message if movie isn't found
                
        except (KeyboardInterrupt, EOFError):
            print("\nSystem closed. Goodbye!")
            break 