from fastapi import APIRouter, HTTPException
from fastapi.responses import JSONResponse
from config.recognition_config import (
    get_config, set_config, update_config, reset_config, 
    apply_preset, ACCURACY_PRESETS, DEFAULT_CONFIG
)
from service.video_stream_service import initialize_models
import logging
import time

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

router = APIRouter()


@router.get("/config")
async def get_current_config():
    """Get current recognition configuration"""
    try:
        config = get_config()
        return JSONResponse(content={
            'success': True,
            'config': config,
            'presets': list(ACCURACY_PRESETS.keys())
        })
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error getting config: {str(e)}")


@router.post("/config")
async def update_recognition_config(updates: dict):
    """Update recognition configuration"""
    try:
        logger.info("=" * 60)
        logger.info("CONFIGURATION UPDATE REQUEST RECEIVED")
        logger.info(f"Updates: {updates}")
        logger.info("=" * 60)
        
        # Validate updates
        valid_keys = set(DEFAULT_CONFIG.keys())
        invalid_keys = set(updates.keys()) - valid_keys
        
        if invalid_keys:
            logger.error(f"Invalid config keys: {invalid_keys}")
            raise HTTPException(
                status_code=400, 
                detail=f"Invalid config keys: {invalid_keys}. Valid keys: {list(valid_keys)}"
            )
        
        # Update configuration
        logger.info("Updating configuration file...")
        update_config(updates)
        logger.info("✓ Configuration file updated successfully")
        
        # Check if models need to be reloaded
        needs_reload = False
        reload_reason = []
        
        if 'detection_score_threshold' in updates:
            needs_reload = True
            reload_reason.append(f"detection_score_threshold changed to {updates['detection_score_threshold']}")
        
        if 'nms_threshold' in updates:
            needs_reload = True
            reload_reason.append(f"nms_threshold changed to {updates['nms_threshold']}")
        
        if 'distance_threshold' in updates:
            logger.info(f"Distance threshold changed to {updates['distance_threshold']} (no model reload needed)")
        
        if 'confidence_threshold' in updates:
            logger.info(f"Confidence threshold changed to {updates['confidence_threshold']} (no model reload needed)")
        
        # Reinitialize models if needed
        if needs_reload:
            logger.info("=" * 60)
            logger.info("RELOADING MODELS...")
            logger.info(f"Reason: {', '.join(reload_reason)}")
            logger.info("=" * 60)
            
            start_time = time.time()
            try:
                result = initialize_models()
                elapsed_time = time.time() - start_time
                
                if result:
                    logger.info("=" * 60)
                    logger.info("✓ MODELS RELOADED SUCCESSFULLY")
                    logger.info(f"Time taken: {elapsed_time:.2f} seconds")
                    logger.info("=" * 60)
                else:
                    logger.error("=" * 60)
                    logger.error("✗ MODEL RELOAD FAILED")
                    logger.error("=" * 60)
                    raise HTTPException(status_code=500, detail="Failed to reload models")
            except Exception as e:
                elapsed_time = time.time() - start_time
                logger.error("=" * 60)
                logger.error(f"✗ ERROR RELOADING MODELS: {str(e)}")
                logger.error(f"Time taken: {elapsed_time:.2f} seconds")
                logger.error("=" * 60)
                raise HTTPException(status_code=500, detail=f"Error reloading models: {str(e)}")
        else:
            logger.info("No model reload needed - configuration changes don't require model reinitialization")
        
        logger.info("Configuration update completed successfully")
        
        return JSONResponse(content={
            'success': True,
            'message': 'Configuration updated successfully',
            'config': get_config(),
            'models_reloaded': needs_reload,
            'reload_reason': reload_reason if needs_reload else None
        })
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error updating config: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Error updating config: {str(e)}")


@router.post("/config/preset/{preset_name}")
async def apply_accuracy_preset(preset_name: str):
    """Apply a preset accuracy configuration"""
    try:
        logger.info("=" * 60)
        logger.info(f"APPLYING PRESET: {preset_name.upper()}")
        logger.info("=" * 60)
        
        if preset_name not in ACCURACY_PRESETS:
            logger.error(f"Invalid preset: {preset_name}")
            raise HTTPException(
                status_code=400,
                detail=f"Invalid preset. Available presets: {list(ACCURACY_PRESETS.keys())}"
            )
        
        preset_config = ACCURACY_PRESETS[preset_name]
        logger.info(f"Preset configuration: {preset_config}")
        
        logger.info("Updating configuration file...")
        apply_preset(preset_name)
        logger.info("✓ Configuration file updated")
        
        logger.info("=" * 60)
        logger.info("RELOADING MODELS...")
        logger.info("Reason: Preset applied (may include detection threshold changes)")
        logger.info("=" * 60)
        
        start_time = time.time()
        try:
            result = initialize_models()
            elapsed_time = time.time() - start_time
            
            if result:
                logger.info("=" * 60)
                logger.info("✓ MODELS RELOADED SUCCESSFULLY")
                logger.info(f"Time taken: {elapsed_time:.2f} seconds")
                logger.info("=" * 60)
            else:
                logger.error("=" * 60)
                logger.error("✗ MODEL RELOAD FAILED")
                logger.error("=" * 60)
                raise HTTPException(status_code=500, detail="Failed to reload models")
        except Exception as e:
            elapsed_time = time.time() - start_time
            logger.error("=" * 60)
            logger.error(f"✗ ERROR RELOADING MODELS: {str(e)}")
            logger.error(f"Time taken: {elapsed_time:.2f} seconds")
            logger.error("=" * 60)
            raise HTTPException(status_code=500, detail=f"Error reloading models: {str(e)}")
        
        return JSONResponse(content={
            'success': True,
            'message': f'Applied preset: {preset_name}',
            'config': get_config(),
            'models_reloaded': True
        })
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error applying preset: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Error applying preset: {str(e)}")


@router.post("/config/reset")
async def reset_to_defaults():
    """Reset configuration to defaults"""
    try:
        logger.info("=" * 60)
        logger.info("RESETTING CONFIGURATION TO DEFAULTS")
        logger.info("=" * 60)
        
        logger.info("Resetting configuration file...")
        reset_config()
        logger.info("✓ Configuration reset to defaults")
        
        logger.info("=" * 60)
        logger.info("RELOADING MODELS...")
        logger.info("Reason: Configuration reset")
        logger.info("=" * 60)
        
        start_time = time.time()
        try:
            result = initialize_models()
            elapsed_time = time.time() - start_time
            
            if result:
                logger.info("=" * 60)
                logger.info("✓ MODELS RELOADED SUCCESSFULLY")
                logger.info(f"Time taken: {elapsed_time:.2f} seconds")
                logger.info("=" * 60)
            else:
                logger.error("=" * 60)
                logger.error("✗ MODEL RELOAD FAILED")
                logger.error("=" * 60)
                raise HTTPException(status_code=500, detail="Failed to reload models")
        except Exception as e:
            elapsed_time = time.time() - start_time
            logger.error("=" * 60)
            logger.error(f"✗ ERROR RELOADING MODELS: {str(e)}")
            logger.error(f"Time taken: {elapsed_time:.2f} seconds")
            logger.error("=" * 60)
            raise HTTPException(status_code=500, detail=f"Error reloading models: {str(e)}")
        
        return JSONResponse(content={
            'success': True,
            'message': 'Configuration reset to defaults',
            'config': get_config(),
            'models_reloaded': True
        })
    except Exception as e:
        logger.error(f"Error resetting config: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Error resetting config: {str(e)}")


@router.get("/config/presets")
async def get_presets():
    """Get available accuracy presets"""
    return JSONResponse(content={
        'success': True,
        'presets': ACCURACY_PRESETS,
        'descriptions': {
            'high_precision': 'Stricter matching - fewer false positives, may miss some matches',
            'balanced': 'Balanced accuracy - good for most use cases',
            'high_recall': 'More lenient matching - catches more matches, may have more false positives'
        }
    })


