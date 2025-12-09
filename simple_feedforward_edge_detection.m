function simple_feedforward_edge_detection()
    % Main execution function to keep workspace clean

    % --- Simulation Parameters ---
    n_runs = 10;
    epochs = 2000;
    
    % Storage for results
    healthy_accuracies = zeros(1, n_runs);
    diseased_accuracies = zeros(1, n_runs);
    
    % Storage for loss curves (we will average these later)
    % Pre-allocate for speed
    healthy_losses = zeros(n_runs, epochs);
    diseased_losses = zeros(n_runs, epochs);

    fprintf('Starting Multi-Layer simulation of %d subjects...\n', n_runs);

    % Variables to store the final weights of the last run for plotting
    final_healthy_W1 = [];
    final_diseased_W1 = [];

    % --- Main Loop---
    for i = 1:n_runs
        % 1. Generate Data
        [X_train, y_train] = generate_data(800);
        [X_test, y_test] = generate_data(200);
        
        % 2. Initialize Models
        % Healthy: High Plasticity (LR=0.5), No Decay
        brain_healthy = init_brain(25, 10, 0.5, 0.05);
        
        % Diseased: Low Plasticity (LR=0.1), High Decay (0.02)
        brain_diseased = init_brain(25, 10, 0.1, 0.02);
        
        % 3. Train Models
        [brain_healthy, h_loss] = train_brain(brain_healthy, X_train, y_train, epochs);
        [brain_diseased, d_loss] = train_brain(brain_diseased, X_train, y_train, epochs);
        
        % Store losses
        healthy_losses(i, :) = h_loss;
        diseased_losses(i, :) = d_loss;
        
        % 4. Test Models
        acc_h = evaluate_brain(brain_healthy, X_test, y_test);
        acc_d = evaluate_brain(brain_diseased, X_test, y_test);
        
        healthy_accuracies(i) = acc_h;
        diseased_accuracies(i) = acc_d;
        
        % Save weights from the last run
        if i == n_runs
            final_healthy_W1 = brain_healthy.W1;
            final_diseased_W1 = brain_diseased.W1;
        end
    end

    % --- Reporting ---
    fprintf('\n--- SIMULATION RESULTS ---\n');
    fprintf('%-20s | %-15s | %-15s\n', 'Metric', 'Healthy', 'Diseased');
    fprintf('%s\n', repmat('-', 1, 56));
    fprintf('%-20s | %.4f          | %.4f\n', 'cv_mean_accuracy', mean(healthy_accuracies), mean(diseased_accuracies));
    fprintf('%-20s | %.4f          | %.4f\n', 'cv_std_accuracy', std(healthy_accuracies), std(diseased_accuracies));

    % --- Visualization ---
    theme(figure('Position', [100, 100, 1200, 400]), "light");

    % Plot 1: Learning Curves
    subplot(1, 3, 1);
    plot(mean(healthy_losses), 'g', 'LineWidth', 2); hold on;
    plot(mean(diseased_losses), 'r--', 'LineWidth', 2);
    title('Learning Curves (Avg 10 Runs)');
    xlabel('Epochs');
    ylabel('Loss (MSE)');
    legend('Healthy', 'Diseased');
    grid on;

    % Plot 2: Healthy Hidden Neurons (First 4)
    subplot(1, 3, 2);
    visualize_features(final_healthy_W1, 'Healthy: First 4 Hidden Neurons');

    % Plot 3: Diseased Hidden Neurons (First 4)
    subplot(1, 3, 3);
    visualize_features(final_diseased_W1, 'Diseased: First 4 Hidden Neurons');
end

% ---------------------------------------------------------
% --- HELPER FUNCTIONS ---
% ---------------------------------------------------------

function [X, y] = generate_data(n_samples)
    X = zeros(n_samples, 25);
    y = zeros(n_samples, 1);
    
    for k = 1:n_samples
        grid = zeros(5, 5);
        if rand > 0.5
            % Horizontal (0)
            row = randi(5);
            grid(row, :) = 1.0;
            label = 0;
        else
            % Vertical (1)
            col = randi(5);
            grid(:, col) = 1.0;
            label = 1;
        end
        
        % Add noise
        grid = grid + randn(5, 5) * 0.1;
        
        % Flatten (Transpose first to match Python row-major flattening)
        X(k, :) = reshape(grid', 1, 25);
        y(k) = label;
    end
end

function brain = init_brain(input_size, hidden_size, lr, decay)
    % Initialize weights using Xavier initialization
    brain.W1 = randn(input_size, hidden_size) * sqrt(1 / input_size);
    brain.b1 = zeros(1, hidden_size);
    brain.W2 = randn(hidden_size, 1) * sqrt(1 / hidden_size);
    brain.b2 = zeros(1, 1);
    brain.lr = lr;
    brain.decay = decay;
end

function z = sigmoid(x)
    z = 1 ./ (1 + exp(-x));
end

function z = relu(x)
    z = max(0, x);
end

function [brain, loss_history] = train_brain(brain, X, y, epochs)
    loss_history = zeros(1, epochs);
    N = size(X, 1);
    
    for e = 1:epochs
        % --- Forward Pass ---
        z1 = (X * brain.W1) + brain.b1;
        a1 = relu(z1);
        z2 = (a1 * brain.W2) + brain.b2;
        y_pred = sigmoid(z2);
        
        % --- Backpropagation ---
        error = y_pred - y;
        
        % Layer 2 Gradients
        dW2 = (a1' * error) / N;
        db2 = sum(error, 1) / N;
        
        % Layer 1 Gradients (Chain rule through ReLU)
        delta_hidden = (error * brain.W2') .* (z1 > 0);
        dW1 = (X' * delta_hidden) / N;
        db1 = sum(delta_hidden, 1) / N;
        
        % --- Update with Disease Dynamics ---
        % W = W - (lr * gradient) - (decay * W)
        brain.W1 = brain.W1 - (brain.lr * dW1) - (brain.decay * brain.W1);
        brain.b1 = brain.b1 - (brain.lr * db1);
        
        brain.W2 = brain.W2 - (brain.lr * dW2) - (brain.decay * brain.W2);
        brain.b2 = brain.b2 - (brain.lr * db2);
        
        % Log Loss
        loss_history(e) = mean((y - y_pred).^2);
    end
end

function acc = evaluate_brain(brain, X, y)
    % Forward pass only
    z1 = (X * brain.W1) + brain.b1;
    a1 = relu(z1);
    z2 = (a1 * brain.W2) + brain.b2;
    probs = sigmoid(z2);
    
    preds = round(probs);
    acc = mean(preds == y);
end

function visualize_features(W1, plot_title)
    % Extracts first 4 neurons and plots them as a 2x2 grid
    % W1 is 25x10 (Inputs x Hidden Neurons)
    
    % Reshape columns into 5x5 grids (Transposed back for display)
    w1 = reshape(W1(:, 1), 5, 5)';
    w2 = reshape(W1(:, 2), 5, 5)';
    w3 = reshape(W1(:, 3), 5, 5)';
    w4 = reshape(W1(:, 4), 5, 5)';
    
    % Combine into one matrix for easy plotting
    combined = [w1, w2; w3, w4];
    
    imagesc(combined);
    colormap('jet'); % or 'parula'
    colorbar;
    title(plot_title);
    axis off; 
    axis equal;
end