package com.metawebthree.user.infrastructure.persistence;

import com.baomidou.mybatisplus.core.conditions.query.LambdaQueryWrapper;
import com.baomidou.mybatisplus.core.conditions.update.LambdaUpdateWrapper;
import com.baomidou.mybatisplus.extension.plugins.pagination.Page;
import com.metawebthree.common.security.EncryptionService;
import com.metawebthree.user.domain.model.UserDO;
import com.metawebthree.user.infrastructure.persistence.mapper.UserMapper;
import lombok.RequiredArgsConstructor;
import lombok.extern.slf4j.Slf4j;
import org.springframework.boot.ApplicationArguments;
import org.springframework.boot.ApplicationRunner;
import org.springframework.boot.autoconfigure.condition.ConditionalOnProperty;
import org.springframework.stereotype.Component;

@Slf4j
@Component
@RequiredArgsConstructor
@ConditionalOnProperty(prefix = "security.encryption.blind-index-backfill", name = "enabled", havingValue = "true")
public class BlindIndexBackfillRunner implements ApplicationRunner {

    private static final int PAGE_SIZE = 500;

    private final UserMapper userMapper;
    private final EncryptionService encryptionService;

    @Override
    public void run(ApplicationArguments args) {
        long updated = 0;
        while (true) {
            LambdaQueryWrapper<UserDO> query = new LambdaQueryWrapper<>();
            query.and(wrapper -> wrapper
                     .and(email -> email.isNull(UserDO::getEmailLookupHash).isNotNull(UserDO::getEmail).ne(UserDO::getEmail, ""))
                    .or(phone -> phone.isNull(UserDO::getPhoneLookupHash).isNotNull(UserDO::getTelephone).ne(UserDO::getTelephone, "")));
            Page<UserDO> page = userMapper.selectPage(new Page<>(1, PAGE_SIZE), query);
            if (page.getRecords().isEmpty()) break;
            for (UserDO user : page.getRecords()) {
                backfillUser(user);
                updated++;
            }
            if (page.getRecords().size() < PAGE_SIZE) break;
        }
        log.info("User PII blind-index backfill completed: processed={}", updated);
    }

    private void backfillUser(UserDO user) {
        LambdaUpdateWrapper<UserDO> update = new LambdaUpdateWrapper<>();
        update.eq(UserDO::getId, user.getId());
        boolean changed = false;
        if (user.getEmail() != null && !user.getEmail().isBlank() && user.getEmailLookupHash() == null) {
            String email = encryptionService.decryptEmail(user.getEmail());
            update.set(UserDO::getEmail, encryptionService.encryptEmail(email));
            update.set(UserDO::getEmailLookupHash, encryptionService.blindIndexEmail(email));
            changed = true;
        }
        if (user.getTelephone() != null && !user.getTelephone().isBlank() && user.getPhoneLookupHash() == null) {
            String phone = encryptionService.decryptPhone(user.getTelephone());
            update.set(UserDO::getTelephone, encryptionService.encryptPhone(phone));
            update.set(UserDO::getPhoneLookupHash, encryptionService.blindIndexPhone(phone));
            changed = true;
        }
        if (changed) {
            userMapper.update(null, update);
        }
    }
}
