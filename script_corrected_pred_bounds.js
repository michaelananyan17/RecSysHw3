// Global variables
let model;
let isTraining = false;

// Initialize application when window loads
window.onload = async function() {
    try {
        // Update status
        updateStatus('Loading MovieLens data...');
        
        // Load data first
        await loadData();
        
        // Populate dropdowns
        populateUserDropdown();
        populateMovieDropdown();
        
        // Update status and start training
        updateStatus('Data loaded. Training model...');
        
        // Train the model
        await trainModel();
        
    } catch (error) {
        console.error('Initialization error:', error);
        updateStatus('Error initializing application: ' + error.message, true);
    }
};

function populateUserDropdown() {
    const userSelect = document.getElementById('user-select');
    userSelect.innerHTML = '';
    
    // Get unique user IDs from the ratings data
    const userIds = [...new Set(ratings.map(r => r.userId))];
    
    // Add users to the dropdown
    userIds.forEach(userId => {
        const option = document.createElement('option');
        option.value = userId;
        option.textContent = `User ${userId}`;
        userSelect.appendChild(option);
    });
}

function populateMovieDropdown() {
    const movieSelect = document.getElementById('movie-select');
    movieSelect.innerHTML = '';
    
    // Add movies
    movies.forEach(movie => {
        const option = document.createElement('option');
        option.value = movie.id;
        option.textContent = movie.year ? `${movie.title} (${movie.year})` : movie.title;
        movieSelect.appendChild(option);
    });
}

async function trainModel() {
    try {
        isTraining = true;
        
        // Define model architecture with proper bounds enforcement
        const numLatentFactors = 10;
        
        // User pathway
        const userInput = tf.input({shape: [1], name: 'user-input'});
        const userEmbedding = tf.layers.embedding({
            inputDim: numUsers + 1,
            outputDim: numLatentFactors,
            embeddingsInitializer: 'glorotNormal',
            embeddingsRegularizer: tf.regularizers.l2({l2: 0.001})
        }).apply(userInput);
        const userFlatten = tf.layers.flatten().apply(userEmbedding);
        
        // User bias
        const userBias = tf.layers.embedding({
            inputDim: numUsers + 1,
            outputDim: 1
        }).apply(userInput);
        const userBiasFlat = tf.layers.flatten().apply(userBias);
        
        // Movie pathway  
        const movieInput = tf.input({shape: [1], name: 'movie-input'});
        const movieEmbedding = tf.layers.embedding({
            inputDim: numMovies + 1,
            outputDim: numLatentFactors,
            embeddingsInitializer: 'glorotNormal',
            embeddingsRegularizer: tf.regularizers.l2({l2: 0.001})
        }).apply(movieInput);
        const movieFlatten = tf.layers.flatten().apply(movieEmbedding);
        
        // Movie bias
        const movieBias = tf.layers.embedding({
            inputDim: numMovies + 1,
            outputDim: 1
        }).apply(movieInput);
        const movieBiasFlat = tf.layers.flatten().apply(movieBias);
        
        // Dot product of embeddings
        const dot = tf.layers.dot({axes: 1}).apply([userFlatten, movieFlatten]);
        
        // Combine dot product with biases
        const sum = tf.layers.add().apply([dot, userBiasFlat, movieBiasFlat]);
        
        // SCALE OUTPUT TO 1-5 RANGE - This is the key fix
        const scaledOutput = tf.layers.lambda({
            function: (x) => {
                // Use sigmoid to bound between 0-1, then scale to 1-5
                return tf.sigmoid(x).mul(4).add(1);
            }
        }).apply(sum);
        
        model = tf.model({
            inputs: [userInput, movieInput],
            outputs: scaledOutput
        });
        
        // Compile with lower learning rate for stability
        const optimizer = tf.train.adam(0.001);
        model.compile({
            optimizer: optimizer,
            loss: 'meanSquaredError'
        });

        // Prepare training data
        const userTensor = tf.tensor2d(ratings.map(r => r.userId), [ratings.length, 1]);
        const movieTensor = tf.tensor2d(ratings.map(r => r.movieId), [ratings.length, 1]);
        const ratingTensor = tf.tensor2d(ratings.map(r => r.rating), [ratings.length, 1]);

        // Train the model
        await model.fit([userTensor, movieTensor], ratingTensor, {
            epochs: 8,
            batchSize: 128,
            validationSplit: 0.1,
            callbacks: {
                onEpochEnd: (epoch, logs) => {
                    const valInfo = logs.val_loss ? `, Val Loss: ${logs.val_loss.toFixed(4)}` : '';
                    updateStatus(`Epoch ${epoch + 1}/8, Loss: ${logs.loss.toFixed(4)}${valInfo}`);
                }
            }
        });
        
        // Clean up tensors
        tf.dispose([userTensor, movieTensor, ratingTensor]);

        updateStatus('Model training complete! Ready for predictions.');
        document.getElementById('predict-btn').disabled = false;
        
        // Test the model to verify bounds
        await testModelBounds();
        
    } catch (error) {
        console.error('Training error:', error);
        updateStatus('Error training model: ' + error.message, true);
    } finally {
        isTraining = false;
    }
}

async function predictRating() {
    if (!model || isTraining) {
        updateResult('Model not ready. Please wait for training to complete.', 'low');
        return;
    }

    try {
        const userId = parseInt(document.getElementById('user-select').value);
        const movieId = parseInt(document.getElementById('movie-select').value);

        if (isNaN(userId) || isNaN(movieId)) {
            updateResult('Please select a user and a movie.', 'low');
            return;
        }

        // Create input tensors
        const userTensor = tf.tensor2d([userId], [1, 1]);
        const movieTensor = tf.tensor2d([movieId], [1, 1]);
        
        // Make prediction
        const prediction = model.predict([userTensor, movieTensor]);
        const rating = await prediction.data();
        let predictedRating = rating[0];
        
        // Clean up tensors
        tf.dispose([userTensor, movieTensor, prediction]);
        
        // DOUBLE SAFETY: Ensure bounds (mathematically should be 1-5 already due to sigmoid scaling)
        predictedRating = Math.max(1.0, Math.min(5.0, predictedRating));
        
        // Display result
        const movie = movies.find(m => m.id === movieId);
        const movieTitle = movie ? (movie.year ? `${movie.title} (${movie.year})` : movie.title) : `Movie ${movieId}`;
        
        let ratingClass = 'medium';
        if (predictedRating >= 4) ratingClass = 'high';
        else if (predictedRating <= 2) ratingClass = 'low';
        
        updateResult(
            `Predicted rating for User ${userId} on "${movieTitle}": <strong>${predictedRating.toFixed(2)}/5</strong>`,
            ratingClass
        );
        
    } catch (error) {
        console.error('Prediction error:', error);
        updateResult('Error making prediction: ' + error.message, 'low');
    }
}

// Test function to verify the model works correctly
async function testModelBounds() {
    console.log('Testing model predictions...');
    
    // Test some random predictions to verify they stay within bounds
    const testPredictions = [];
    const testCount = 10;
    
    for (let i = 0; i < testCount; i++) {
        const randomUser = Math.floor(Math.random() * numUsers) + 1;
        const randomMovie = Math.floor(Math.random() * Math.min(100, numMovies)) + 1;
        
        const userTensor = tf.tensor2d([randomUser], [1, 1]);
        const movieTensor = tf.tensor2d([randomMovie], [1, 1]);
        const prediction = model.predict([userTensor, movieTensor]);
        const rating = await prediction.data();
        
        testPredictions.push({
            user: randomUser,
            movie: randomMovie,
            rating: rating[0]
        });
        
        tf.dispose([userTensor, movieTensor, prediction]);
    }
    
    // Check bounds
    const minRating = Math.min(...testPredictions.map(p => p.rating));
    const maxRating = Math.max(...testPredictions.map(p => p.rating));
    
    console.log(`Test results - Min: ${minRating.toFixed(2)}, Max: ${maxRating.toFixed(2)}`);
    
    if (minRating >= 1.0 && maxRating <= 5.0) {
        console.log('✅ Model predictions are correctly bounded between 1.0 and 5.0');
    } else {
        console.error('❌ Model predictions are out of bounds!');
    }
    
    // Check for uniform predictions
    const ratings = testPredictions.map(p => p.rating);
    const uniqueRatings = new Set(ratings.map(r => r.toFixed(1)));
    console.log(`Unique rating values in test: ${uniqueRatings.size}`);
    
    if (uniqueRatings.size > 3) {
        console.log('✅ Model shows good prediction diversity');
    } else {
        console.log('⚠️ Model may be producing uniform predictions');
    }
}

// UI helper functions
function updateStatus(message, isError = false) {
    const statusElement = document.getElementById('status');
    statusElement.textContent = message;
    statusElement.style.borderLeftColor = isError ? '#e74c3c' : '#3498db';
    statusElement.style.background = isError ? '#fdedec' : '#f8f9fa';
}

function updateResult(message, className = '') {
    const resultElement = document.getElementById('result');
    resultElement.innerHTML = message;
    resultElement.className = `result ${className}`;
}