document.addEventListener('DOMContentLoaded', () => {
    const form = document.getElementById('predictionForm');
    const inputs = form.querySelectorAll('input, select');
    const progressBar = document.getElementById('formProgress');
    
    // Update progress bar as user fills the form
    const updateProgress = () => {
        let filled = 0;
        inputs.forEach(input => {
            if (input.value.trim() !== '') {
                filled++;
            }
        });
        const percentage = (filled / inputs.length) * 100;
        progressBar.style.width = `${percentage}%`;
    };

    inputs.forEach(input => {
        input.addEventListener('change', updateProgress);
        input.addEventListener('input', updateProgress);
    });

    // Form Submission
    form.addEventListener('submit', async (e) => {
        e.preventDefault();
        
        const submitBtn = document.getElementById('submitBtn');
        const btnSpinner = document.getElementById('btnSpinner');
        const btnText = document.getElementById('btnText');
        
        // UI Loading state
        submitBtn.disabled = true;
        btnSpinner.classList.remove('d-none');
        btnText.innerHTML = 'Analyzing...';
        
        // Gather data
        const formData = new FormData(form);
        const data = Object.fromEntries(formData.entries());
        
        try {
            const response = await fetch('/predict', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json'
                },
                body: JSON.stringify(data)
            });
            
            const result = await response.json();
            
            if (response.ok) {
                showResult(result.prediction);
            } else {
                alert('Error: ' + (result.error || 'Something went wrong.'));
            }
        } catch (error) {
            console.error('Error:', error);
            alert('Failed to connect to the server.');
        } finally {
            // Reset UI
            submitBtn.disabled = false;
            btnSpinner.classList.add('d-none');
            btnText.innerHTML = 'Analyze Wellness Risk <i class="fas fa-arrow-right ms-2"></i>';
        }
    });

    function showResult(prediction) {
        const resultModal = new bootstrap.Modal(document.getElementById('resultModal'));
        const resultText = document.getElementById('resultText');
        const resultIcon = document.getElementById('resultIcon');
        const resultMessage = document.getElementById('resultMessage');
        
        resultText.textContent = `${prediction} Risk`;
        
        // Remove previous color classes
        resultText.classList.remove('risk-low', 'risk-moderate', 'risk-high');
        
        if (prediction === 'Low') {
            resultText.classList.add('risk-low');
            resultIcon.innerHTML = '<i class="fas fa-shield-alt text-success"></i>';
            resultMessage.textContent = 'Great job! Your current lifestyle and factors indicate a low risk of mental wellness issues. Keep up the good habits!';
        } else if (prediction === 'Moderate') {
            resultText.classList.add('risk-moderate');
            resultIcon.innerHTML = '<i class="fas fa-exclamation-triangle text-warning"></i>';
            resultMessage.textContent = 'You are at a moderate risk. Consider making some positive changes to your sleep, diet, or social activities, and don\'t hesitate to talk to someone if you feel stressed.';
        } else {
            resultText.classList.add('risk-high');
            resultIcon.innerHTML = '<i class="fas fa-heartbeat text-danger"></i>';
            resultMessage.textContent = 'Your results indicate a high risk. It is highly recommended to seek support from a counselor, therapist, or a trusted adult. You don\'t have to go through this alone.';
        }
        
        resultModal.show();
    }
});
