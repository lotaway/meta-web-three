package com.metawebthree.common.security;

import lombok.RequiredArgsConstructor;
import lombok.extern.slf4j.Slf4j;
import org.aspectj.lang.ProceedingJoinPoint;
import org.aspectj.lang.annotation.Around;
import org.aspectj.lang.annotation.Aspect;

import java.lang.reflect.Field;
import java.lang.reflect.Method;
import java.util.List;

/**
 * Aspect for automatically encrypting/decrypting fields annotated with @EncryptField
 * Applies to entity save/update operations and query operations
 */
@Slf4j
@Aspect
@RequiredArgsConstructor
public class EncryptionAspect {
    
    private final EncryptionService encryptionService;
    
    /**
     * Encrypt fields before saving entity
     * Applies to methods that save or update entities
     */
    @Around("@annotation(org.springframework.transaction.annotation.Transactional) && " +
            "(execution(* com.metawebthree..*.save*(..)) || " +
            "execution(* com.metawebthree..*.update*(..)) || " +
            "execution(* com.metawebthree..*.create*(..)))")
    public Object encryptBeforeSave(ProceedingJoinPoint joinPoint) throws Throwable {
        Object[] args = joinPoint.getArgs();
        
        // Encrypt sensitive fields in arguments
        for (Object arg : args) {
            if (arg != null) {
                encryptFields(arg);
            }
        }
        
        // Proceed with method execution
        Object result = joinPoint.proceed();
        
        // Decrypt sensitive fields in result (for returning to caller)
        if (result != null) {
            decryptFields(result);
        }
        
        return result;
    }
    
    /**
     * Decrypt fields after querying entities
     * Applies to methods that query entities
     */
    @Around("execution(* com.metawebthree..*.find*(..)) || " +
            "execution(* com.metawebthree..*.get*(..)) || " +
            "execution(* com.metawebthree..*.query*(..)) || " +
            "execution(* com.metawebthree..*.list*(..)) || " +
            "execution(* com.metawebthree..*.search*(..))")
    public Object decryptAfterQuery(ProceedingJoinPoint joinPoint) throws Throwable {
        // Proceed with method execution
        Object result = joinPoint.proceed();
        
        // Decrypt sensitive fields in result
        if (result != null) {
            if (result instanceof Iterable<?> items) {
                for (Object item : items) {
                    if (item != null) {
                        decryptFields(item);
                    }
                }
            } else if (!decryptPageRecords(result)) {
                decryptFields(result);
            }
        }
        
        return result;
    }
    
    private boolean decryptPageRecords(Object result) {
        try {
            Method getRecords = result.getClass().getMethod("getRecords");
            Object records = getRecords.invoke(result);
            if (records instanceof Iterable<?> items) {
                for (Object item : items) {
                    if (item != null) {
                        decryptFields(item);
                    }
                }
                return true;
            }
        } catch (NoSuchMethodException e) {
            return false;
        } catch (Exception e) {
            throw new IllegalStateException("Failed to decrypt paged records", e);
        }
        return false;
    }

    /**
     * Encrypt fields annotated with @EncryptField
     */
    private void encryptFields(Object obj) {
        try {
            Field[] fields = obj.getClass().getDeclaredFields();
            for (Field field : fields) {
                if (field.isAnnotationPresent(EncryptField.class)) {
                    EncryptField annotation = field.getAnnotation(EncryptField.class);
                    if (annotation.encrypt()) {
                        field.setAccessible(true);
                        Object value = field.get(obj);
                        if (value != null && value instanceof String) {
                            String plaintext = (String) value;
                            String encrypted = encryptionService.encrypt(plaintext);
                            field.set(obj, encrypted);
                            log.debug("Encrypted field {} for class {}", field.getName(), obj.getClass().getSimpleName());
                        }
                    }
                }
            }
        } catch (Exception e) {
            log.error("Failed to encrypt fields for class {}", obj.getClass().getName(), e);
            throw new IllegalStateException("Field encryption failed", e);
        }
    }
    
    /**
     * Decrypt fields annotated with @EncryptField
     */
    private void decryptFields(Object obj) {
        try {
            Field[] fields = obj.getClass().getDeclaredFields();
            for (Field field : fields) {
                if (field.isAnnotationPresent(EncryptField.class)) {
                    EncryptField annotation = field.getAnnotation(EncryptField.class);
                    if (annotation.encrypt()) {
                        field.setAccessible(true);
                        Object value = field.get(obj);
                        if (value != null && value instanceof String) {
                            String ciphertext = (String) value;
                            String decrypted = encryptionService.decrypt(ciphertext);
                            field.set(obj, decrypted);
                            log.debug("Decrypted field {} for class {}", field.getName(), obj.getClass().getSimpleName());
                        }
                    }
                }
            }
        } catch (Exception e) {
            log.error("Failed to decrypt fields for class {}", obj.getClass().getName(), e);
            throw new IllegalStateException("Field decryption failed", e);
        }
    }
}