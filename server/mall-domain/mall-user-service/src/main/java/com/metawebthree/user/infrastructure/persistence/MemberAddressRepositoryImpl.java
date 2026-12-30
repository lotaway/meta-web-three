package com.metawebthree.user.infrastructure.persistence;

import com.baomidou.mybatisplus.core.conditions.query.LambdaQueryWrapper;
import com.baomidou.mybatisplus.core.conditions.update.LambdaUpdateWrapper;
import com.metawebthree.user.domain.model.MemberAddress;
import com.metawebthree.user.domain.repository.MemberAddressRepository;
import com.metawebthree.user.infrastructure.persistence.mapper.MemberAddressMapper;
import lombok.RequiredArgsConstructor;
import org.springframework.stereotype.Repository;

import java.util.List;
import java.util.Optional;

@Repository
@RequiredArgsConstructor
public class MemberAddressRepositoryImpl implements MemberAddressRepository {

    private final MemberAddressMapper memberAddressMapper;

    @Override
    public void save(MemberAddress address) {
        if (address.getId() == null) {
            memberAddressMapper.insert(address);
        } else {
            memberAddressMapper.updateById(address);
        }
    }

    @Override
    public boolean updateForMember(MemberAddress address, Long memberId) {
        return memberAddressMapper.update(address, new LambdaUpdateWrapper<MemberAddress>()
                .eq(MemberAddress::getId, address.getId())
                .eq(MemberAddress::getMemberId, memberId)) > 0;
    }

    @Override
    public Optional<MemberAddress> findByIdAndMemberId(Long id, Long memberId) {
        return Optional.ofNullable(memberAddressMapper.selectOne(new LambdaQueryWrapper<MemberAddress>()
                .eq(MemberAddress::getId, id)
                .eq(MemberAddress::getMemberId, memberId)));
    }

    @Override
    public List<MemberAddress> findByMemberId(Long memberId) {
        return memberAddressMapper.selectList(new LambdaQueryWrapper<MemberAddress>()
                .eq(MemberAddress::getMemberId, memberId));
    }

    @Override
    public boolean deleteByIdAndMemberId(Long id, Long memberId) {
        return memberAddressMapper.delete(new LambdaQueryWrapper<MemberAddress>()
                .eq(MemberAddress::getId, id)
                .eq(MemberAddress::getMemberId, memberId)) > 0;
    }

    @Override
    public void clearDefaultStatus(Long memberId) {
        memberAddressMapper.update(null, new LambdaUpdateWrapper<MemberAddress>()
                .set(MemberAddress::isDefaultStatus, false)
                .eq(MemberAddress::getMemberId, memberId)
                .eq(MemberAddress::isDefaultStatus, true));
    }
}
