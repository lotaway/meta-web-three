package com.metawebthree.common.security;

import com.baomidou.mybatisplus.core.metadata.IPage;
import com.metawebthree.common.dto.ApiResponse;
import lombok.RequiredArgsConstructor;
import lombok.extern.slf4j.Slf4j;
import org.aspectj.lang.ProceedingJoinPoint;
import org.aspectj.lang.annotation.Around;
import org.aspectj.lang.annotation.Aspect;

import java.lang.reflect.Field;

@Slf4j
@Aspect
@RequiredArgsConstructor
public class EncryptionAspect {

    private final EncryptionService encryptionService;

    @Around("@annotation(org.springframework.transaction.annotation.Transactional) && "
            + "(execution(* com.metawebthree..*.save*(..)) || "
            + "execution(* com.metawebthree..*.update*(..)) || "
            + "execution(* com.metawebthree..*.create*(..)))")
    public Object encryptBeforeSave(ProceedingJoinPoint joinPoint) throws Throwable {
        for (Object arg : joinPoint.getArgs()) {
            if (arg != null) {
                encryptFields(arg);
            }
        }
        Object result = joinPoint.proceed();
        if (result != null) {
            decryptFields(result);
        }
        return result;
    }

    @Around("execution(* com.metawebthree..*.find*(..)) || "
            + "execution(* com.metawebthree..*.get*(..)) || "
            + "execution(* com.metawebthree..*.query*(..)) || "
            + "execution(* com.metawebthree..*.list*(..)) || "
            + "execution(* com.metawebthree..*.search*(..))")
    public Object decryptAfterQuery(ProceedingJoinPoint joinPoint) throws Throwable {
        Object result = joinPoint.proceed();
        if (result != null) {
            decryptFields(result);
        }
        return result;
    }

    private void encryptFields(Object value) {
        if (value == null) {
            return;
        }
        if (value instanceof ApiResponse<?> response) {
            encryptFields(response.getData());
            return;
        }
        if (value instanceof IPage<?> page) {
            if (page.getRecords() != null) {\n                page.getRecords().forEach(this::encryptFields);\n            }
            return;
        }
        if (value instanceof Iterable<?> values) {
            values.forEach(this::encryptFields);
            return;
        }
        for (Field field : value.getClass().getDeclaredFields()) {
            if (!field.isAnnotationPresent(EncryptField.class)) {
                continue;
            }
            EncryptField annotation = field.getAnnotation(EncryptField.class);
            if (!annotation.encrypt()) {
                continue;
            }
            try {
                field.setAccessible(true);
                Object fieldValue = field.get(value);
                if (fieldValue instanceof String text) {
                    String encrypted = switch (field.getName()) {
                        case "email" -> encryptionService.encryptEmail(text);
                        case "telephone" -> encryptionService.encryptPhone(text);
                        default -> encryptionService.encryptIfNeeded(text);
                    };
                    field.set(value, encrypted);
                }
            } catch (Exception exception) {
                log.error("Failed to encrypt sensitive field {} on {}", field.getName(), value.getClass().getName(), exception);
                throw new IllegalStateException("Field encryption failed", exception);
            }
        }
    }

    private void decryptFields(Object value) {
        if (value == null) {
            return;
        }
        if (value instanceof ApiResponse<?> response) {
            decryptFields(response.getData());
            return;
        }
        if (value instanceof IPage<?> page) {
            if (page.getRecords() != null) {\n                page.getRecords().forEach(this::decryptFields);\n            }
            return;
        }
        if (value instanceof Iterable<?> values) {
            values.forEach(this::decryptFields);
            return;
        }
        for (Field field : value.getClass().getDeclaredFields()) {
            if (!field.isAnnotationPresent(EncryptField.class)) {
                continue;
            }
            EncryptField annotation = field.getAnnotation(EncryptField.class);
            if (!annotation.encrypt()) {
                continue;
            }
            try {
                field.setAccessible(true);
                Object fieldValue = field.get(value);
                if (fieldValue instanceof String text) {
                    String decrypted = switch (field.getName()) {
                        case "email" -> encryptionService.decryptEmail(text);
                        case "telephone" -> encryptionService.decryptPhone(text);
                        default -> encryptionService.decrypt(text);
                    };
                    field.set(value, decrypted);
                }
            } catch (Exception exception) {
                log.error("Failed to decrypt sensitive field {} on {}", field.getName(), value.getClass().getName(), exception);
                throw new IllegalStateException("Field decryption failed", exception);
            }
        }
    }
}
