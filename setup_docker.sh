#!/bin/bash

# BDD100K YOLOv5s Object Detection - Docker Setup Script
# Automated setup and management of Docker containers

set -e

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Function to print colored output
print_status() {
    echo -e "${BLUE}[INFO]${NC} $1"
}

print_success() {
    echo -e "${GREEN}[SUCCESS]${NC} $1"
}

print_warning() {
    echo -e "${YELLOW}[WARNING]${NC} $1"
}

print_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

# Function to check if Docker is installed
check_docker() {
    if ! command -v docker &> /dev/null; then
        print_error "Docker is not installed. Please install Docker first."
        exit 1
    fi
    
    if ! command -v docker-compose &> /dev/null; then
        print_error "Docker Compose is not installed. Please install Docker Compose first."
        exit 1
    fi
    
    print_success "Docker and Docker Compose are installed"
}

# Function to build all images
build_images() {
    print_status "Building Docker images..."
    
    # Build production image
    print_status "Building production image..."
    docker build --target production -t bdd100k-yolov5s:latest .
    
    # Build training image
    print_status "Building training image..."
    docker build --target training -t bdd100k-yolov5s:training .
    
    # Build Jupyter image
    print_status "Building Jupyter image..."
    docker build --target jupyter -t bdd100k-yolov5s:jupyter .
    
    # Build development image
    print_status "Building development image..."
    docker build --target development -t bdd100k-yolov5s:dev .
    
    print_success "All images built successfully"
}

# Function to run inference
run_inference() {
    local max_images=${1:-1000}
    local iou_threshold=${2:-0.5}
    local conf_threshold=${3:-0.4}
    
    print_status "Running inference with max_images=$max_images, iou_threshold=$iou_threshold, conf_threshold=$conf_threshold"
    
    # Create output directory if it doesn't exist
    mkdir -p outputs results_per_class_final
    
    docker run --rm \
        -v "$(pwd)/bdd100k_images_100k:/app/bdd100k_images_100k:ro" \
        -v "$(pwd)/bdd100k_labels_release:/app/bdd100k_labels_release:ro" \
        -v "$(pwd)/pretrained_yolov5s:/app/pretrained_yolov5s:ro" \
        -v "$(pwd)/outputs:/app/outputs" \
        -v "$(pwd)/results_per_class_final:/app/results_per_class_final" \
        bdd100k-yolov5s:latest \
        python inference.py \
            --input bdd100k_images_100k/bdd100k/images/100k/val \
            --output results_per_class_final \
            --max-images "$max_images" \
            --iou-threshold "$iou_threshold" \
            --conf "$conf_threshold"
    
    print_success "Inference completed. Results saved to results_per_class_final/"
}

# Function to run training
run_training() {
    local epochs=${1:-3}
    local batch_size=${2:-4}
    
    print_status "Running training with epochs=$epochs, batch_size=$batch_size"
    
    # Create necessary directories
    mkdir -p yolo_dataset pretrained_yolov5s/runs
    
    docker run --rm \
        -v "$(pwd)/bdd100k_images_100k:/app/bdd100k_images_100k:ro" \
        -v "$(pwd)/bdd100k_labels_release:/app/bdd100k_labels_release:ro" \
        -v "$(pwd)/yolo_dataset:/app/yolo_dataset" \
        -v "$(pwd)/pretrained_yolov5s:/app/pretrained_yolov5s" \
        bdd100k-yolov5s:training \
        bash -c "
            python prepare_training_data.py &&
            python train_final.py --epochs $epochs --batch-size $batch_size
        "
    
    print_success "Training completed. Model weights saved to pretrained_yolov5s/runs/evolution/weights/"
}

# Function to start Jupyter notebook
start_jupyter() {
    local port=${1:-8888}
    
    print_status "Starting Jupyter notebook on port $port"
    print_warning "Access Jupyter at: http://localhost:$port"
    print_warning "Use Ctrl+C to stop the server"
    
    docker run --rm -p "$port:8888" \
        -v "$(pwd):/app/workspace" \
        -v "$(pwd)/bdd100k_images_100k:/app/bdd100k_images_100k:ro" \
        -v "$(pwd)/bdd100k_labels_release:/app/bdd100k_labels_release:ro" \
        -v "$(pwd)/pretrained_yolov5s:/app/pretrained_yolov5s:ro" \
        bdd100k-yolov5s:jupyter
}

# Function to start development environment
start_dev() {
    print_status "Starting development environment"
    print_warning "Use 'exit' to stop the container"
    
    docker run --rm -it \
        -v "$(pwd):/app" \
        -v "$(pwd)/bdd100k_images_100k:/app/bdd100k_images_100k:ro" \
        -v "$(pwd)/bdd100k_labels_release:/app/bdd100k_labels_release:ro" \
        bdd100k-yolov5s:dev \
        /bin/bash
}

# Function to clean up Docker resources
cleanup() {
    print_status "Cleaning up Docker resources..."
    
    # Stop and remove containers
    docker-compose down 2>/dev/null || true
    
    # Remove images
    docker rmi bdd100k-yolov5s:latest bdd100k-yolov5s:training bdd100k-yolov5s:jupyter bdd100k-yolov5s:dev 2>/dev/null || true
    
    # Remove unused images
    docker image prune -f
    
    print_success "Cleanup completed"
}

# Function to show help
show_help() {
    echo "BDD100K YOLOv5s Object Detection - Docker Setup Script"
    echo ""
    echo "Usage: $0 [COMMAND] [OPTIONS]"
    echo ""
    echo "Commands:"
    echo "  build                    Build all Docker images"
    echo "  inference [MAX_IMAGES] [IOU_THRESHOLD] [CONF_THRESHOLD]"
    echo "                          Run inference (default: 1000 0.5 0.4)"
    echo "  training [EPOCHS] [BATCH_SIZE]"
    echo "                          Run training (default: 3 4)"
    echo "  jupyter [PORT]           Start Jupyter notebook (default: 8888)"
    echo "  dev                      Start development environment"
    echo "  cleanup                  Clean up Docker resources"
    echo "  help                     Show this help message"
    echo ""
    echo "Examples:"
    echo "  $0 build"
    echo "  $0 inference 500 0.6 0.3"
    echo "  $0 training 5 8"
    echo "  $0 jupyter 9999"
    echo "  $0 dev"
    echo "  $0 cleanup"
}

# Main script logic
main() {
    case "${1:-help}" in
        "build")
            check_docker
            build_images
            ;;
        "inference")
            check_docker
            run_inference "$2" "$3" "$4"
            ;;
        "training")
            check_docker
            run_training "$2" "$3"
            ;;
        "jupyter")
            check_docker
            start_jupyter "$2"
            ;;
        "dev")
            check_docker
            start_dev
            ;;
        "cleanup")
            cleanup
            ;;
        "help"|*)
            show_help
            ;;
    esac
}

# Run main function with all arguments
main "$@"
