package com.metawebthree.common.security;

import com.metawebthree.common.dto.ApiResponse;
import lombok.RequiredArgsConstructor;
import lombok.extern.slf4j.Slf4j;
import org.aspectj.lang.ProceedingJoinPoint;
import org.aspectj.lang.annotation.Around;
import org.aspectj.lang.annotation.Aspect;

import java.lang.reflect.Field;
import java.util.function.Consumer;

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

    private boolean isMybatisPage(Object value) {
        for (Class<?> type = value.getClass(); type != null; type = type.getSuperclass()) {
            for (Class<?> contract : type.getInterfaces()) {
                if (isMybatisPageContract(contract)) {
                    return true;
                }
            }
        }
        return false;
    }

    private boolean isMybatisPageContract(Class<?> contract) {
        if ("com.baomidou.mybatisplus.core.metadata.IPage".equals(contract.getName())) {
            return true;
        }
        for (Class<?> parent : contract.getInterfaces()) {
            if (isMybatisPageContract(parent)) {
                return true;
            }
        }
        return false;
    }

    private void processPageRecords(Object page, Consumer<Object> processor) {
        try {
            Object records = page.getClass().getMethod("getRecords").invoke(page);
            if (records instanceof Iterable<?> values) {
                values.forEach(processor);
            }
        } catch (ReflectiveOperationException exception) {
            throw new IllegalStateException("Failed to process paginated encryption result", exception);
        }
    }

    private void encryptFields(Object value) {
        processFields(value, this::encryptText);
    }

    private void decryptFields(Object value) {
        processFields(value, this::decryptText);
    }

    private String encryptText(String fieldName, String value) {
        return switch (fieldName) {
            case "email" -> encryptionService.encryptEmail(value);
            case "telephone" -> encryptionService.encryptPhone(value);
            default -> encryptionService.encryptIfNeeded(value);
        };
    }

    private String decryptText(String fieldName, String value) {
        return switch (fieldName) {
            case "email" -> encryptionService.decryptEmail(value);
            case "telephone" -> encryptionService.decryptPhone(value);
            default -> encryptionService.decrypt(value);
        };
    }

    private void processFields(Object value, java.util.function.BiFunction<String, String, String> transformer) {
        if (value == null) return;
        if (value instanceof ApiResponse<?> response) {
            processFields(response.getData(), transformer);
            return;
        }
        if (isMybatisPage(value)) {
            processPageRecords(value, record -> processFields(record, transformer));
            return;
        }
        if (value instanceof Iterable<?> values) {
            values.forEach(item -> processFields(item, transformer));
            return;
        }
        for (Field field : value.getClass().getDeclaredFields()) {
            processSensitiveField(value, field, transformer);
        }
    }

    private void processSensitiveField(
            Object value,
            Field field,
            java.util.function.BiFunction<String, String, String> transformer) {
        EncryptField annotation = field.getAnnotation(EncryptField.class);
        if (annotation == null || !annotation.encrypt()) return;
        try {
            field.setAccessible(true);
            Object fieldValue = field.get(value);
            if (fieldValue instanceof String text) field.set(value, transformer.apply(field.getName(), text));
        } catch (Exception exception) {
            log.error("Failed to process sensitive field {} on {}",
                    field.getName(), value.getClass().getName(), exception);
            throw new IllegalStateException("Sensitive field processing failed", exception);
        }
    }

}
