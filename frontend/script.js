const API_URL = 'http://localhost:5000';

document.getElementById('prediction-form').addEventListener('submit', async (e) => {
    e.preventDefault();

    const formData = new FormData(e.target);
    const data = Object.fromEntries(formData.entries());

    // Convert numeric fields based on valid numeric names
    const numericFields = ['Age', 'Attendance_Rate', 'GPA_Previous_Semester', 'Parent_Income', 'Study_Hours_Per_Week', 'Distance_From_Home_Km', 'Tuition_Payments_Late'];

    numericFields.forEach(field => {
        if (data[field]) {
            data[field] = parseFloat(data[field]);
        }
    });

    try {
        const response = await fetch(`${API_URL}/predict`, {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify(data)
        });

        const result = await response.json();

        if (response.ok) {
            displayResult(result);
        } else {
            alert('Error: ' + result.error);
        }
    } catch (error) {
        console.error('Error:', error);
        alert('Failed to connect to the server.');
    }
});

function displayResult(result) {
    const card = document.getElementById('result-card');
    const circle = document.getElementById('risk-circle');
    const label = document.getElementById('risk-label');
    const percentage = document.getElementById('risk-percentage');

    card.style.display = 'block';

    // Reset classes
    circle.className = 'risk-circle';

    const probPercent = Math.round(result.dropout_probability * 100);
    percentage.textContent = `${probPercent}%`;

    if (result.risk_level === 'High') {
        circle.classList.add('risk-high');
        label.textContent = 'High Dropout Risk';
        label.style.color = '#d63031';
    } else if (result.risk_level === 'Medium') {
        circle.classList.add('risk-medium');
        label.textContent = 'Medium Dropout Risk';
        label.style.color = '#fdcb6e';
    } else {
        circle.classList.add('risk-low');
        label.textContent = 'Low Dropout Risk';
        label.style.color = '#00b894';
    }

    // Scroll to result
    card.scrollIntoView({ behavior: 'smooth' });
}

async function uploadData() {
    const fileInput = document.getElementById('csv-upload');
    const statusText = document.getElementById('upload-status');
    const file = fileInput.files[0];

    if (!file) {
        alert('Please select a CSV file first.');
        return;
    }

    const formData = new FormData();
    formData.append('file', file);

    statusText.textContent = 'Uploading and Retraining...';

    try {
        const response = await fetch(`${API_URL}/upload`, {
            method: 'POST',
            body: formData
        });

        const result = await response.json();

        if (response.ok) {
            statusText.textContent = 'Success! Model retrained.';
            statusText.style.color = '#00b894';

            // Reload images to show new stats (add timestamp to bust cache)
            const timestamp = new Date().getTime();
            document.getElementById('plot-importance').src = `${API_URL}/plots/feature_importance.png?t=${timestamp}`;
            document.getElementById('plot-correlation').src = `${API_URL}/plots/correlation_matrix.png?t=${timestamp}`;
            document.getElementById('plot-distribution').src = `${API_URL}/plots/target_distribution.png?t=${timestamp}`;

        } else {
            statusText.textContent = 'Error: ' + result.error;
            statusText.style.color = '#d63031';
        }
    } catch (error) {
        statusText.textContent = 'Network Error';
        console.error(error);
    }
}
