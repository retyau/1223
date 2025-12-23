def main():
    """Training example"""
    # Configuration
    config = {
        'data_dir': 'path/to/your/dataset',
        'batch_size': 32,
        'epochs': 50,
        'device': 'cuda' if torch.cuda.is_available() else 'cpu',
        'save_dir': 'training_results'
    }
    
    print(f"Using device: {config['device']}")
    
    # Create data loaders
    train_loader, val_loader = get_data_loaders(
        data_dir=config['data_dir'],
        batch_size=config['batch_size'],
        feature_types=['mfcc', 'chroma'],
        use_augmentation=True
    )
    
    # Create models
    teacher_model = TeacherModel(
        num_classes=2,
        img_backbone='resnet50',
        audio_feat_dims={'mfcc': (20, 500), 'chroma': (12, 500)}
    )
    
    student_model = StudentModel(
        num_classes=2,
        img_backbone='mobilenet_v3_large',
        audio_feat_dims={'mfcc': (20, 500), 'chroma': (12, 500)}
    )
    
    # Create knowledge distillation trainer
    distillation = AdvancedKnowledgeDistillation(
        teacher_model=teacher_model,
        student_model=student_model,
        train_loader=train_loader,
        val_loader=val_loader,
        device=torch.device(config['device']),
        save_dir=config['save_dir']
    )
    
    # Run training
    print("Starting knowledge distillation training...")
    history = distillation.run_distillation(epochs=config['epochs'])
    
    # Print results
    final_student_acc = history['student_accuracy'][-1]
    final_teacher_acc = history['teacher_accuracy'][-1]
    performance_retention = final_student_acc / final_teacher_acc
    
    print(f"\nTraining completed!")
    print(f"Final student accuracy: {final_student_acc:.2f}%")
    print(f"Final teacher accuracy: {final_teacher_acc:.2f}%")
    print(f"Performance retention: {performance_retention:.3f}")

if __name__ == "__main__":
    main()