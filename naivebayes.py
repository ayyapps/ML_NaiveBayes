import pandas as pd

# Load the dataset from CSV file
sentiment_data = pd.read_csv('tweet_dataset.csv', encoding='unicode_escape')
sentiment_data.head()  # Display the first few rows

sentiment_data.info()  # Show info about the DataFrame

print(sentiment_data.isna().sum())  # Check for missing values

# Select input (features) and output (labels) columns
input_data = sentiment_data['selected_text']
output_data = sentiment_data['sentiment']

print(input_data.shape)  # Print shape of input data
print(output_data.shape)  # Print shape of output data

print(input_data)  # Print input data
print(output_data)  # Print output data

from sklearn.model_selection import train_test_split
# Split data into training and testing sets (70% train, 30% test)
input_data_train, input_data_test, output_data_train, output_data_test = train_test_split(
    input_data, output_data, test_size=0.3
)
print(input_data_train.shape)  # Print shape of training input
print(input_data_test.shape)   # Print shape of testing input

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline

# Create a pipeline with TF-IDF vectorizer and Naive Bayes classifier
model = make_pipeline(TfidfVectorizer(), MultinomialNB())
model.fit(input_data_train, output_data_train)  # Train the model

# Predict sentiment for the test set
predicted_sentiment = model.predict(input_data_test)
print(predicted_sentiment)  # Print predicted sentiments
print(input_data_train.shape)
print(input_data_test.shape)

from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Compute confusion matrix
confusion_matrix(output_data_test, predicted_sentiment)
# Print classification report
print(classification_report(output_data_test, predicted_sentiment))
# Print accuracy score
print(accuracy_score(output_data_test, predicted_sentiment))

# Display confusion matrix as a DataFrame with labels
print(pd.DataFrame(
    confusion_matrix(output_data_test, predicted_sentiment),
    columns=['Predicted Negative', 'Predicted Neutral', 'Predicted Positive'],
    index=['Actual Negative', 'Actual Neutral', 'Actual Positive']
))

from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
# Calculate and print accuracy score
accuracy_score = accuracy_score(output_data_test, predicted_sentiment)
print(f'Accuracy: {accuracy_score:.2f}')
print(classification_report(output_data_test, predicted_sentiment))

# Define a function to predict sentiment for a given text
def predict_sentiment(text, train = input_data_train, model=model):
    prediction = model.predict([text])
    return prediction[0]

# Test the prediction function with example sentences
print(predict_sentiment('I love python programming!'))
print(predict_sentiment('I hate python programming!'))
print(predict_sentiment('I am okay with python programming.'))
