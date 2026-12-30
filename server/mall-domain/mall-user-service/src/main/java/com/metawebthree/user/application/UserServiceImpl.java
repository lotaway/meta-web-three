package com.metawebthree.user.application;

import com.baomidou.mybatisplus.core.metadata.IPage;
import com.baomidou.mybatisplus.core.toolkit.IdWorker;
import com.baomidou.mybatisplus.extension.plugins.pagination.Page;
import com.baomidou.mybatisplus.extension.service.impl.ServiceImpl;
import com.github.yulichang.wrapper.MPJLambdaWrapper;
import com.metawebthree.author.AuthorDO;
import com.metawebthree.common.VO.PageConfigVO;
import com.metawebthree.common.security.EncryptionService;
import com.metawebthree.common.exception.BusinessException;
import com.metawebthree.common.enums.ResponseStatus;
import com.metawebthree.common.utils.UserRole;
import com.metawebthree.user.infrastructure.persistence.mapper.Web3UserMapper;
import com.metawebthree.user.infrastructure.persistence.mapper.UserMapper;
import com.metawebthree.user.infrastructure.persistence.mapper.UserRoleMappingMapper;
import com.metawebthree.common.utils.DateEnum;
import com.metawebthree.common.utils.UserJwtUtil;
import com.metawebthree.user.domain.model.TokenMappingDO;
import com.metawebthree.user.domain.model.UserDO;
import com.metawebthree.user.domain.model.UserRoleMappingDO;
import com.metawebthree.user.domain.model.Web3UserDO;
import com.metawebthree.user.application.dto.SubTokenDTO;
import com.metawebthree.user.application.dto.TokenResponseDTO;
import com.metawebthree.user.application.dto.UserDTO;
import com.metawebthree.user.domain.ports.ReferralBindingPort;
import com.metawebthree.user.infrastructure.persistence.mapper.TokenMappingMapper;

import lombok.extern.slf4j.Slf4j;

import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.security.SecureRandom;
import java.util.HexFormat;
import java.util.Date;
import java.util.List;
import java.util.concurrent.TimeUnit;

import org.springframework.data.redis.core.StringRedisTemplate;
import org.springframework.stereotype.Service;
import org.springframework.transaction.annotation.Transactional;

@Slf4j
@Service
public class UserServiceImpl extends ServiceImpl<UserMapper, UserDO> implements UserService {

    private static final SecureRandom SECURE_RANDOM = new SecureRandom();
    private static final String AUTH_CODE_PREFIX = "auth:code:";
    private static final long AUTH_CODE_EXPIRE_SECONDS = 300; // 5 minutes
    private static final String REFRESH_TOKEN_PREFIX = "refresh:token:";
    private static final long ACCESS_TOKEN_EXPIRE_HOURS = 2; // Access token expires in 2 hours
    private static final long REFRESH_TOKEN_EXPIRE_DAYS = 30; // Refresh token expires in 30 days

    private final PageConfigVO pageConfigVo;
    private final EncryptionService encryptionService;

    private final UserMapper userMapper;
    private final Web3UserMapper web3UserMapper;
    private final UserRoleMappingMapper userRoleMappingMapper;
    private final TokenMappingMapper tokenMappingMapper;
    private final UserJwtUtil jwtUtil;
    private final ReferralBindingPort referralBindingPort;
    private final StringRedisTemplate redisTemplate;

    public UserServiceImpl(PageConfigVO pageConfigVo, EncryptionService encryptionService, UserMapper userMapper, Web3UserMapper web3UserMapper,
            UserRoleMappingMapper userRoleMappingMapper, TokenMappingMapper tokenMappingMapper, UserJwtUtil jwtUtil,
            ReferralBindingPort referralBindingPort, StringRedisTemplate redisTemplate) {
        this.pageConfigVo = pageConfigVo;
        this.encryptionService = encryptionService;
        this.userMapper = userMapper;
        this.web3UserMapper = web3UserMapper;
        this.userRoleMappingMapper = userRoleMappingMapper;
        this.tokenMappingMapper = tokenMappingMapper;
        this.jwtUtil = jwtUtil;
        this.referralBindingPort = referralBindingPort;
        this.redisTemplate = redisTemplate;
    }

    public IPage<UserDTO> getUserList(int pageNum, UserDTO userDTO, AuthorDO authorDO) {
        // QueryWrapper<UserPojo> userQueryWrapper = new QueryWrapper<>();
        // userQueryWrapper.select("id", "email", "authorId", "typeId").like("email",
        // email).eq("user_type", user_type).eq("user_type", userType).and(wrapper ->
        // wrapper.inSql("User.author_id", "select author_id from Author where real_name
        // =" + realName));
        var wrapper = new MPJLambdaWrapper<UserDO>();
        wrapper.select(UserDO::getId, UserDO::getEmail)
                .select(AuthorDO::getUserId, AuthorDO::getRealName)
                .select(UserRoleMappingDO::getUserRoleId)
                .select(Web3UserDO::getWalletAddress)
                .leftJoin(
                        AuthorDO.class,
                        AuthorDO::getUserId,
                        UserDO::getId)
                .leftJoin(
                        Web3UserDO.class,
                        Web3UserDO::getUserId,
                        UserDO::getId)
                .leftJoin(
                        UserRoleMappingDO.class,
                        UserRoleMappingDO::getUserId,
                        UserDO::getId)
                .eq(
                        AuthorDO::getIsEnable,
                        true)
                .like(
                        AuthorDO::getRealName,
                        authorDO.getRealName())
                .eq(
                        UserDTO::getUserRoleId,
                        userDTO.getUserRoleId())
                .and(userDTO.getEmail() != null, query -> query
                        .eq(UserDO::getEmail, encryptionService.encryptLegacyEmail(userDTO.getEmail()))
                        .or()
                        .eq(UserDO::getEmail, userDTO.getEmail()));
        return getUserList(pageNum, wrapper);
    }

    public IPage<UserDTO> getUserList() {
        return getUserList(1);
    }

    @Override
    public UserDTO getUserById(Long id) {
        var wrapper = new MPJLambdaWrapper<UserDO>();
        wrapper.select(UserDO::getId, UserDO::getEmail)
                .select(AuthorDO::getUserId, AuthorDO::getRealName)
                .select(UserRoleMappingDO::getUserRoleId)
                .select(Web3UserDO::getWalletAddress)
                .leftJoin(
                        AuthorDO.class,
                        AuthorDO::getUserId,
                        UserDO::getId)
                .leftJoin(
                        Web3UserDO.class,
                        Web3UserDO::getUserId,
                        UserDO::getId)
                .leftJoin(
                        UserRoleMappingDO.class,
                        UserRoleMappingDO::getUserId,
                        UserDO::getId)
                .eq(UserDO::getId, id);
        return userMapper.selectJoinOne(UserDTO.class, wrapper);
    }

    public IPage<UserDTO> getUserList(int pageNum) {
        return getUserList(pageNum, pageConfigVo.getPageSize());
    }

    public IPage<UserDTO> getUserList(int pageNum, int pageSize) {
        return getUserList(pageNum, (UserDTO) null, pageSize);
    }

    public IPage<UserDTO> getUserList(Integer pageNum, UserDTO userDTO, Integer pageSize) {
        Page<UserDTO> page = new Page<>(pageNum, pageSize);
        MPJLambdaWrapper<UserDO> wrapper = new MPJLambdaWrapper<>();
        wrapper.selectAll(UserDO.class)
                .select(UserRoleMappingDO::getUserRoleId)
                .select(Web3UserDO::getWalletAddress)
                .leftJoin(UserRoleMappingDO.class, UserRoleMappingDO::getUserId, UserDO::getId)
                .leftJoin(Web3UserDO.class, Web3UserDO::getUserId, UserDO::getId);
        if (userDTO != null) {
            if (userDTO.getEmail() != null) {
                wrapper.and(query -> query
                        .eq(UserDO::getEmailLookupHash, encryptionService.blindIndexEmail(userDTO.getEmail()))
                        .or()
                        .eq(UserDO::getEmail, encryptionService.encryptEmail(userDTO.getEmail()))
                        .or()
                        .eq(UserDO::getEmail, userDTO.getEmail()));
            }
            if (userDTO.getUserRoleId() != null) {
                wrapper.eq(UserRoleMappingDO::getUserRoleId, userDTO.getUserRoleId());
            }
        }
        return userMapper.selectJoinPage(page, UserDTO.class, wrapper);
    }

    public IPage<UserDTO> getUserList(Integer pageNum, MPJLambdaWrapper<UserDO> wrapper) {
        return getUserList(pageNum, wrapper, pageConfigVo.getPageSize());
    }

    public IPage<UserDTO> getUserList(Integer pageNum, MPJLambdaWrapper<UserDO> wrapper, Integer pageSize) {
        Page<UserDTO> page = new Page<>(pageNum, pageSize);
        return userMapper.selectJoinPage(page, UserDTO.class, wrapper);
    }

    @Transactional
    public Long createUser(String email, String password) throws NoSuchAlgorithmException {
        return createUser(email, password, UserRole.USER);
    }

    @Transactional
    public Long createUser(String email, String password, UserRole userRoleId) throws NoSuchAlgorithmException {
        return createUserWithReferrer(email, password, userRoleId, null);
    }

    @Transactional
    public Long createUserWithReferrer(String email, String password, UserRole userRoleId, Long referrerId)
            throws NoSuchAlgorithmException {
        UserDO userDO = new UserDO();
        userDO.setId(IdWorker.getId());
        userDO.setUsername("user_" + userDO.getId());
        userDO.setEmail(encryptionService.encryptEmail(email));
        userDO.setEmailLookupHash(encryptionService.blindIndexEmail(email));
        userDO.setPassword(md5Encrypt(password));
        userDO.setTypeId(userRoleId.getValue());
        UserRoleMappingDO userRoleMappingDO = UserRoleMappingDO.builder()
                .id(IdWorker.getId())
                .userId(userDO.getId())
                .userRoleId(userRoleId)
                .build();
        int result = userMapper.insert(userDO);
        int result2 = userRoleMappingMapper.insert(userRoleMappingDO);
        if (result != 1 || result2 != 1) {
            throw new IllegalStateException("User creation was incomplete");
        }
        bindReferralIfNeeded(userDO.getId(), referrerId);
        // userMapper.selectCount()
        return userDO.getId();
    }

    private void bindReferralIfNeeded(Long userId, Long referrerId) {
        if (referrerId == null || referrerId <= 0) {
            return;
        }
        referralBindingPort.bind(userId, referrerId);
    }

    @Transactional
    public Long createUser(String email, String password, UserRole userRoleId, String walletAddress)
            throws NoSuchAlgorithmException {
        UserDO userDO = new UserDO();
        userDO.setId(IdWorker.getId());
        userDO.setUsername("user_" + userDO.getId());
        userDO.setEmail(encryptionService.encryptEmail(email));
        userDO.setPassword(md5Encrypt(password));
        userDO.setTypeId(userRoleId.getValue());
        UserRoleMappingDO userRoleMappingDO = UserRoleMappingDO
                .builder()
                .id(IdWorker.getId())
                .userId(userDO.getId())
                .userRoleId(userRoleId)
                .build();
        Web3UserDO web3UserDO = Web3UserDO
                .builder()
                .id(IdWorker.getId())
                .userId(userDO.getId())
                .walletAddress(walletAddress)
                .build();
        // int result = userMapper.createUserWithWallet(userDO);
        int result = userMapper.insert(userDO);
        int result2 = userRoleMappingMapper.insert(userRoleMappingDO);
        int result3 = web3UserMapper.insert(web3UserDO);
        if (result != 1 || result2 != 1 || result3 != 1) {
            throw new IllegalStateException("Wallet user creation was incomplete");
        }
        return userDO.getId();
    }

    private String md5Encrypt(String password) throws NoSuchAlgorithmException {
        MessageDigest md = MessageDigest.getInstance("MD5");
        byte[] hash = md.digest(password.getBytes());
        StringBuilder sb = new StringBuilder();
        for (byte b : hash) {
            sb.append(String.format("%02x", b));
        }
        return sb.toString();
    }

    public boolean deleteUser(Long id) {
        return userMapper.deleteById(id) == 1;
    }

    public boolean deleteUsers(Long[] ids) {
        boolean result = true;
        userMapper.deleteById(ids);
        return result;
    }

    public UserDTO validateUser(String email, String password, Long userRoleId) throws NoSuchAlgorithmException {
        // 根据邮箱和类型ID查询用户
        UserDTO user = userMapper.findByEmailAndTypeId(email, encryptionService.encryptLegacyEmail(email), encryptionService.blindIndexEmail(email), userRoleId);
        if (user == null) {
            return null;
        }
        user.setEmail(encryptionService.decryptEmail(user.getEmail()));
        String encryptedPassword = md5Encrypt(password);
        if (!user.getPassword().equals(encryptedPassword)) {
            return null;
        }

        return user;
    }

    @Transactional
    public UserDTO findOrCreateUserByWallet(String walletAddress) {
        String normalized = normalizeWalletAddress(walletAddress);
        UserDTO existing = userMapper.findByWalletAddress(normalized);
        if (existing != null) {
            existing.setEmail(encryptionService.decryptEmail(existing.getEmail()));
            return existing;
        }
        return createWalletUser(normalized);
    }

    private String normalizeWalletAddress(String walletAddress) {
        if (walletAddress == null || walletAddress.isBlank()) {
            throw new IllegalArgumentException("Wallet address is required");
        }
        return walletAddress.trim().toLowerCase(java.util.Locale.ROOT);
    }

    private UserDTO createWalletUser(String walletAddress) {
        try {
            UserDO user = buildWalletUser(walletAddress);
            persistWalletUser(user, walletAddress);
            UserDTO created = new UserDTO();
            created.setId(user.getId());
            created.setUserRoleId(UserRole.USER);
            return created;
        } catch (NoSuchAlgorithmException e) {
            throw new IllegalStateException("Unable to initialize wallet user credentials", e);
        }
    }

    private UserDO buildWalletUser(String walletAddress) throws NoSuchAlgorithmException {
        byte[] secret = new byte[32];
        SECURE_RANDOM.nextBytes(secret);
        UserDO user = new UserDO();
        user.setId(IdWorker.getId());
        user.setUsername(walletUsername(walletAddress));
        user.setPassword(md5Encrypt(HexFormat.of().formatHex(secret)));
        user.setTypeId(UserRole.USER.getValue());
        return user;
    }

    private void persistWalletUser(UserDO user, String walletAddress) {
        UserRoleMappingDO roleMapping = UserRoleMappingDO.builder()
                .id(IdWorker.getId())
                .userId(user.getId())
                .userRoleId(UserRole.USER)
                .build();
        Web3UserDO web3User = Web3UserDO.builder()
                .id(IdWorker.getId())
                .userId(user.getId())
                .walletAddress(walletAddress)
                .build();
        if (userMapper.insert(user) != 1 || userRoleMappingMapper.insert(roleMapping) != 1
                || web3UserMapper.insert(web3User) != 1) {
            throw new IllegalStateException("Wallet user creation was incomplete");
        }
    }

    private String walletUsername(String walletAddress) throws NoSuchAlgorithmException {
        byte[] digest = MessageDigest.getInstance("SHA-256")
                .digest(walletAddress.getBytes(java.nio.charset.StandardCharsets.UTF_8));
        return "wallet_" + HexFormat.of().formatHex(digest, 0, 28);
    }

    @Transactional
    public SubTokenDTO createSubToken(String parentToken, List<String> permissions, Long expiresInHours) {
        try {
            var claims = jwtUtil.tryDecode(parentToken);
            if (claims.isEmpty()) {
                throw new IllegalArgumentException("Invalid parent token");
            }
            Long userId = jwtUtil.getUserId(claims.get());
            Date expiration = new Date(System.currentTimeMillis() + (expiresInHours != null ? expiresInHours : 1L) * DateEnum.ONE_HOUR.getValue());
            String childToken = jwtUtil.generate(
                userId.toString(),
                jwtUtil.generateClaimsMap(jwtUtil.getUserName(claims.get()), jwtUtil.getUserRole(claims.get())),
                expiration);
            TokenMappingDO tokenMapping = TokenMappingDO.builder()
                .id(IdWorker.getId())
                .parentToken(parentToken)
                .childToken(childToken)
                .userId(userId)
                .permissions(permissions != null ? String.join(",", permissions) : "")
                .expiresAt(expiration)
                .isRevoked(false)
                .createdAt(new Date())
                .updatedAt(new Date())
                .build();

            tokenMappingMapper.insert(tokenMapping);

            return SubTokenDTO.builder()
                .token(childToken)
                .expiresAt(tokenMapping.getExpiresAt())
                .permissions(permissions)
                .parentToken(parentToken)
                .build();

        } catch (Exception e) {
            log.error("Failed to create sub-token", e);
            throw new BusinessException(ResponseStatus.SYSTEM_ERROR, "Failed to create sub-token: " + e.getMessage());
        }
    }

    public boolean validateSubToken(String childToken) {
        try {
            TokenMappingDO mapping = tokenMappingMapper.findValidTokenMapping(childToken);
            if (mapping == null) {
                return false;
            }
            
            // 检查父token是否仍然有效
            var parentClaims = jwtUtil.tryDecode(mapping.getParentToken());
            return parentClaims.isPresent() && !jwtUtil.isTokenExpired(parentClaims.get().getExpiration());
        } catch (Exception e) {
            log.error("Failed to validate sub-token", e);
            return false;
        }
    }

    @Override
    public String generateAuthCode(String telephone) {
        String authCode = String.valueOf((int) (Math.random() * 900000) + 100000);
        log.info("Authentication code generated");
        // 集成 Redis 存储验证码，设置 5 分钟过期
        String key = AUTH_CODE_PREFIX + telephone;
        redisTemplate.opsForValue().set(key, authCode, AUTH_CODE_EXPIRE_SECONDS, TimeUnit.SECONDS);
        return authCode;
    }

    public boolean verifyAuthCode(String telephone, String authCode) {
        String key = AUTH_CODE_PREFIX + telephone;
        String storedCode = redisTemplate.opsForValue().get(key);
        if (storedCode == null) {
            log.warn("Authentication code is missing or expired");
            return false;
        }
        boolean valid = storedCode.equals(authCode);
        if (valid) {
            // 验证成功后删除验证码，防止重复使用
            redisTemplate.delete(key);
            log.info("Authentication code verified");
        } else {
            log.warn("Authentication code validation failed");
        }
        return valid;
    }

    @Override
    @Transactional
    public void updatePassword(String telephone, String password, String authCode) {
        try {
            // 验证 authCode（从 Redis 获取并校验）
            if (!verifyAuthCode(telephone, authCode)) {
                throw new IllegalArgumentException("验证码错误或已过期");
            }
            UserDO user = userMapper.selectByTelephone(telephone, encryptionService.encryptLegacyEmail(telephone), telephone, encryptionService.encryptLegacyPhone(telephone), encryptionService.blindIndexEmail(telephone), encryptionService.blindIndexPhone(telephone), telephone);
            if (user == null) {
                throw new IllegalArgumentException("用户不存在");
            }
            String email = encryptionService.decryptEmail(user.getEmail());
            String phone = encryptionService.decryptPhone(user.getTelephone());
            user.setEmail(encryptionService.encryptEmail(email));
            user.setEmailLookupHash(encryptionService.blindIndexEmail(email));
            user.setTelephone(encryptionService.encryptPhone(phone));
            user.setPhoneLookupHash(encryptionService.blindIndexPhone(phone));
            user.setPassword(md5Encrypt(password));
            userMapper.updateById(user);
            log.info("Password updated");
        } catch (Exception e) {
            log.error("修改密码失败: {}", e.getMessage());
            throw new BusinessException(ResponseStatus.SYSTEM_ERROR, "Password change failed", e);
        }
    }

    @Override
    public String refreshToken(String oldToken) {
        try {
            var claims = jwtUtil.tryDecode(oldToken);
            if (claims.isEmpty()) {
                return null;
            }
            
            if (jwtUtil.isTokenExpired(claims.get().getExpiration())) {
                return null;
            }
            
            Long userId = jwtUtil.getUserId(claims.get());
            String userName = jwtUtil.getUserName(claims.get());
            UserRole role = jwtUtil.getUserRole(claims.get());
            
            return jwtUtil.generate(userId.toString(), jwtUtil.generateClaimsMap(userName, role));
        } catch (Exception e) {
            log.error("刷新Token失败: {}", e.getMessage());
            return null;
        }
    }

    @Override
    public UserDTO validateUserByPhone(String telephone, String authCode) {
        UserDO user = userMapper.selectByTelephone(telephone, encryptionService.encryptLegacyEmail(telephone), telephone, encryptionService.encryptLegacyPhone(telephone), encryptionService.blindIndexEmail(telephone), encryptionService.blindIndexPhone(telephone), telephone);
        if (user == null) {
            log.warn("Phone authentication user lookup failed");
            return null;
        }
        
        // 使用 Redis 验证验证码
        if (!verifyAuthCode(telephone, authCode)) {
            log.warn("Authentication code validation failed");
            return null;
        }
        
        UserDTO dto = new UserDTO();
        dto.setId(user.getId());
        dto.setEmail(encryptionService.decryptEmail(user.getEmail()));
        dto.setTypeId(user.getTypeId());
        return dto;
    }

    @Override
    public TokenResponseDTO generateTokens(Long userId, String userName, UserRole role) {
        // Generate access token (short-lived)
        Date accessTokenExpireTime = new Date(System.currentTimeMillis() + ACCESS_TOKEN_EXPIRE_HOURS * DateEnum.ONE_HOUR.getValue());
        String accessToken = jwtUtil.generate(
            userId.toString(),
            jwtUtil.generateClaimsMap(userName, role),
            accessTokenExpireTime
        );

        // Generate refresh token (long-lived)
        Date refreshTokenExpireTime = new Date(System.currentTimeMillis() + REFRESH_TOKEN_EXPIRE_DAYS * DateEnum.ONE_DAY.getValue());
        String refreshToken = jwtUtil.generate(
            userId.toString() + ":refresh",
            jwtUtil.generateClaimsMap(userName, role),
            refreshTokenExpireTime
        );

        // Store refresh token in Redis with userId mapping
        String refreshTokenKey = REFRESH_TOKEN_PREFIX + refreshToken;
        redisTemplate.opsForValue().set(
            refreshTokenKey,
            userId.toString(),
            REFRESH_TOKEN_EXPIRE_DAYS,
            TimeUnit.DAYS
        );

        log.info("Generated tokens for userId: {}, accessTokenExpiresAt: {}", userId, accessTokenExpireTime);

        return TokenResponseDTO.builder()
            .accessToken(accessToken)
            .refreshToken(refreshToken)
            .accessTokenExpiresAt(accessTokenExpireTime)
            .refreshTokenExpiresAt(refreshTokenExpireTime)
            .expiresInSeconds(ACCESS_TOKEN_EXPIRE_HOURS * 3600L)
            .build();
    }

    @Override
    public TokenResponseDTO refreshTokenWithRotation(String refreshToken) {
        try {
            // Validate refresh token
            if (!validateRefreshToken(refreshToken)) {
                log.warn("Invalid refresh token");
                return null;
            }

            // Decode refresh token to get user info
            var claims = jwtUtil.tryDecode(refreshToken);
            if (claims.isEmpty()) {
                log.warn("Failed to decode refresh token");
                return null;
            }

            if (jwtUtil.isTokenExpired(claims.get().getExpiration())) {
                log.warn("Refresh token expired");
                return null;
            }

            // Extract userId from token subject (format: userId:refresh)
            String subject = claims.get().getSubject();
            Long userId = Long.parseLong(subject.replace(":refresh", ""));
            String userName = jwtUtil.getUserName(claims.get());
            UserRole role = jwtUtil.getUserRole(claims.get());

            // Invalidate old refresh token (rotation)
            String oldRefreshTokenKey = REFRESH_TOKEN_PREFIX + refreshToken;
            redisTemplate.delete(oldRefreshTokenKey);

            // Generate new token pair
            log.info("Rotating refresh token for userId: {}", userId);
            return generateTokens(userId, userName, role);

        } catch (Exception e) {
            log.error("Failed to refresh token with rotation: {}", e.getMessage());
            return null;
        }
    }

    @Override
    public boolean validateRefreshToken(String refreshToken) {
        try {
            // Check if refresh token exists in Redis
            String refreshTokenKey = REFRESH_TOKEN_PREFIX + refreshToken;
            String userId = redisTemplate.opsForValue().get(refreshTokenKey);
            
            if (userId == null) {
                log.warn("Refresh token not found in Redis or expired");
                return false;
            }

            // Also verify JWT structure
            var claims = jwtUtil.tryDecode(refreshToken);
            if (claims.isEmpty()) {
                log.warn("Refresh token JWT is invalid");
                return false;
            }

            // Check if token is expired
            if (jwtUtil.isTokenExpired(claims.get().getExpiration())) {
                log.warn("Refresh token JWT is expired");
                redisTemplate.delete(refreshTokenKey);
                return false;
            }

            return true;
        } catch (Exception e) {
            log.error("Failed to validate refresh token: {}", e.getMessage());
            return false;
        }
    }
}
