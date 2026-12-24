package com.metawebthree.user.infrastructure.persistence.migration;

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
@ConditionalOnProperty(prefix = "security.encryption.migration", name = "enabled", havingValue = "true")
public class UserPiiEncryptionMigrationRunner implements ApplicationRunner {

    private static final int PAGE_SIZE = 500;

    private final UserMapper userMapper;
    private final EncryptionService encryptionService;

    @Override
    public void run(ApplicationArguments args) {
        int pageNumber = 1;
        int updatedRows = 0;

        while (true) {
            Page<UserDO> page = userMapper.selectPage(
                    new Page<>(pageNumber, PAGE_SIZE),
                    new LambdaQueryWrapper<UserDO>()
                            .select(UserDO::getId, UserDO::getEmail, UserDO::getTelephone)
                            .orderByAsc(UserDO::getId));

            for (UserDO user : page.getRecords()) {
                LambdaUpdateWrapper<UserDO> update = new LambdaUpdateWrapper<UserDO>()
                        .eq(UserDO::getId, user.getId());
                boolean changed = false;

                if (needsEncryption(user.getEmail())) {
                    update.set(UserDO::getEmail, encryptionService.encryptEmail(user.getEmail()));
                    changed = true;
                }

                if (needsEncryption(user.getTelephone())) {
                    update.set(UserDO::getTelephone, encryptionService.encryptPhone(user.getTelephone()));
                    changed = true;
                }

                if (changed) updatedRows += userMapper.update(null, update);
            }

            if (pageNumber >= page.getPages()) break;
            pageNumber++;
        }

        log.info("User PII encryption migration completed. Updated {} rows.", updatedRows);
    }

    private boolean needsEncryption(String value) {
        return value != null && !value.isBlank() && !encryptionService.isEncrypted(value);
    }
}
