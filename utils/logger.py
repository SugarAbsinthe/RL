import os
import time
import numpy as np
import tensorflow as tf


class Logger:
    def __init__(self, log_dir, exp_name, log_to_file=True, log_to_tensorboard=True):
        """
        Initialize the Logger.

        Args:
            log_dir (str): Directory to save logs.
            exp_name (str): Name of the experiment.
            log_to_file (bool): Whether to log to a file.
            log_to_tensorboard (bool): Whether to log to TensorBoard.
        """
        self.log_dir = log_dir
        self.exp_name = exp_name
        self.log_to_file = log_to_file
        self.log_to_tensorboard = log_to_tensorboard

        # Create log directory if it doesn't exist
        os.makedirs(self.log_dir, exist_ok=True)

        # Initialize TensorBoard writer if enabled
        if self.log_to_tensorboard:
            self.tb_log_dir = os.path.join(self.log_dir, "tensorboard")
            self.tb_writer = tf.summary.create_file_writer(self.tb_log_dir)

        # Initialize file logger if enabled
        if self.log_to_file:
            self.log_file = os.path.join(self.log_dir, f"{exp_name}_log.txt")
            with open(self.log_file, 'w') as f:
                f.write(f"Experiment: {exp_name}\n")
                f.write(f"Start Time: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
                f.write("=" * 80 + "\n")

    def log_scalar(self, tag, value, step):
        """
        Log a scalar value.

        Args:
            tag (str): Tag for the scalar.
            value (float): Value to log.
            step (int): Training step.
        """
        # Log to TensorBoard
        if self.log_to_tensorboard:
            with self.tb_writer.as_default():
                tf.summary.scalar(tag, value, step=step)

        # Log to file
        if self.log_to_file:
            with open(self.log_file, 'a') as f:
                f.write(f"Step: {step}, Tag: {tag}, Value: {value:.6f}\n")

    def log_histogram(self, tag, values, step):
        """
        Log a histogram of values.

        Args:
            tag (str): Tag for the histogram.
            values (np.array): Values to log.
            step (int): Training step.
        """
        if self.log_to_tensorboard:
            with self.tb_writer.as_default():
                tf.summary.histogram(tag, values, step=step)

    def log_text(self, text):
        """
        Log custom text.

        Args:
            text (str): Text to log.
        """
        if self.log_to_file:
            with open(self.log_file, 'a') as f:
                f.write(text + "\n")

    def log_config(self, config):
        """
        Log configuration parameters.

        Args:
            config (dict): Configuration dictionary.
        """
        if self.log_to_file:
            with open(self.log_file, 'a') as f:
                f.write("\nConfiguration Parameters:\n")
                f.write("-" * 80 + "\n")
                for key, value in config.items():
                    f.write(f"{key}: {value}\n")
                f.write("-" * 80 + "\n")

    def close(self):
        """Close the logger and flush all logs."""
        if self.log_to_tensorboard:
            self.tb_writer.flush()  # Ensure all pending summaries are written
            self.tb_writer.close()

        if self.log_to_file:
            with open(self.log_file, 'a') as f:
                f.write("\n" + "=" * 80 + "\n")
                f.write(f"End Time: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
                f.write("=" * 80 + "\n")